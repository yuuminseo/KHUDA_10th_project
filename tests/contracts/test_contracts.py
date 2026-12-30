"""파이프라인 문서의 예시("이 보고서 좀 자연스럽게 다듬어 줘")를 계약으로 표현할 수 있는지 확인한다."""

from datetime import UTC, datetime

import pytest
from pydantic import TypeAdapter, ValidationError

from promptfit.contracts.memory import MemoryItem, MemoryKind, RetrievedMemory
from promptfit.contracts.pipeline import (
    Action,
    Completed,
    Evidence,
    EvidenceSource,
    IntentInput,
    NeedsAnswer,
    PipelineResult,
    PromptRequest,
    Question,
    SlotDecision,
    TargetModel,
)

REQUEST = PromptRequest(
    user_id="u1",
    instruction="이 보고서 좀 자연스럽게 다듬어 줘",
    document="본 연구는 다음을 분석하였다.",
    target_model=TargetModel.CLAUDE,
)
TONE_MEMORY = MemoryItem(
    id="m1",
    user_id="u1",
    kind=MemoryKind.HABIT,
    slot="말투",
    value="학술적",
    source_text="학술적인 말투로 써 줘",
    user_confirmed=True,
    updated_at=datetime(2026, 12, 28, tzinfo=UTC),
)
FROM_MEMORY = Evidence(source=EvidenceSource.MEMORY, memory_id="m1")
FROM_DEFAULT = Evidence(source=EvidenceSource.DEFAULT)
FROM_ANSWER = Evidence(source=EvidenceSource.USER_ANSWER)

TONE = SlotDecision(
    slot="말투",
    action=Action.INFER,
    value="학술적, ~다 체",
    confidence=0.9,
    evidence=(FROM_MEMORY, Evidence(source=EvidenceSource.DOCUMENT, text="분석하였다")),
)
LENGTH = SlotDecision(
    slot="분량", action=Action.INFER, value="기존과 비슷하게", confidence=0.6, evidence=(FROM_DEFAULT,)
)
ASK_SCOPE = SlotDecision(
    slot="수정 범위", action=Action.ASK, confidence=0.3, reason="근거 부족, 오판 영향 높음"
)
QUESTION = Question(
    slot="수정 범위",
    text="어디까지 수정할까요?",
    options=("맞춤법만", "문장 표현 개선", "문단 구성까지"),
)
PENDING = NeedsAnswer(
    request=REQUEST,
    task_type="교정",
    task_confidence=1,
    decisions=(TONE, LENGTH, ASK_SCOPE),
    unresolved_slots=("독자",),
    question=QUESTION,
)
DONE = Completed(
    request=REQUEST,
    task_type="교정",
    task_confidence=1,
    decisions=(
        TONE,
        LENGTH,
        SlotDecision(
            slot="수정 범위",
            action=Action.CONFIRM,
            value="문장 표현 개선",
            confidence=1,
            evidence=(FROM_ANSWER,),
        ),
    ),
    prompt="[역할]\n당신은 한국어 학술 문서 교정 전문가입니다.",
)


@pytest.mark.parametrize("result", [PENDING, DONE])
def test_result_survives_json_round_trip(result):
    adapter = TypeAdapter(PipelineResult)
    assert adapter.validate_json(adapter.dump_json(result)) == result


def test_intent_input_survives_json_round_trip():
    intent = IntentInput(
        instruction=REQUEST.instruction,
        document_type="학술 보고서",
        document_tone="~다",
        relevant_memory=(RetrievedMemory(item=TONE_MEMORY, relevance=0.9),),
    )
    assert IntentInput.model_validate_json(intent.model_dump_json()) == intent


@pytest.mark.parametrize(
    "fields",
    [
        {"action": Action.ASK, "value": "맞춤법만"},
        {"action": Action.INFER, "evidence": (FROM_DEFAULT,)},
        {"action": Action.INFER, "value": "학술적"},
        {"action": Action.CONFIRM, "value": "학술적", "evidence": (FROM_MEMORY,)},
    ],
    ids=["ask에 값", "값 없는 infer", "근거 없는 infer", "메모리만으로 confirm"],
)
def test_invalid_decisions_are_rejected(fields):
    with pytest.raises(ValidationError):
        SlotDecision(slot="말투", confidence=0.5, **fields)


@pytest.mark.parametrize(
    "fields",
    [{"source": EvidenceSource.MEMORY}, {"source": EvidenceSource.REQUEST, "memory_id": "m1"}],
)
def test_memory_id_must_match_source(fields):
    with pytest.raises(ValidationError):
        Evidence(**fields)


def test_only_the_questioned_slot_may_be_ask():
    other = SlotDecision(slot="목표", action=Action.ASK, confidence=0.1)
    for decisions in [(TONE,), (ASK_SCOPE, other)]:
        with pytest.raises(ValidationError):
            NeedsAnswer(request=REQUEST, task_type="교정", task_confidence=1, decisions=decisions, question=QUESTION)


def test_completed_cannot_keep_ask():
    with pytest.raises(ValidationError):
        Completed(request=REQUEST, task_type="교정", task_confidence=1, decisions=(ASK_SCOPE,), prompt="...")


def test_slot_cannot_appear_twice():
    with pytest.raises(ValidationError):
        Completed(
            request=REQUEST,
            task_type="교정",
    task_confidence=1,
            decisions=(TONE,),
            unresolved_slots=("말투",),
            prompt="...",
        )
