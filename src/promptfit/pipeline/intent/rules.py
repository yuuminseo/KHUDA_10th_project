"""규칙 기반 판단기. 학습 모델이 없거나 품질 기준에 미달할 때 사용한다."""

import re

from ...contracts.memory import RetrievedMemory
from ...contracts.pipeline import (
    Evidence,
    EvidenceSource,
    IntentInput,
    IntentPrediction,
    PromptMode,
    SlotPrediction,
    expression_slot,
)
from .. import catalog
from ..analysis import FOLLOWUP, clean_topic, find_task
from ..catalog import SlotSpec
from ..expressions import find_expressions

EXPLICIT = 1.0
GUESSED = 0.7  # 문장 구조나 원본 글의 말투로 짐작한 값
UNSURE = 0.5  # 사용자가 확인하지 않았거나 서로 충돌하는 메모리

# 문서 이름 앞의 말이 이런 단어뿐이면 주제로 보지 않는다. 예: "이번 과제 보고서"
_NOT_TOPIC = set("이 그 이번 과제 숙제 연구 실험 주간 월간 사업 최종 중간 짧은 긴 새 새로운 좀 학교 회사 업무".split())
# 주제는 명사구이므로 이런 말이 나오면 그 뒤부터 본다. 예: "블로그에 올릴 제주도 여행" -> 제주도 여행
_NOT_NOUN = re.compile(
    r"(?:는|은|쓴|때|에|께|한테|에게|까지|해서|하고|으로|바탕|(?<!역)할|쓸|낼|릴|드릴|\S{2}로|대상)$"
)


class RuleJudge:
    def predict(self, intent_input: IntentInput) -> IntentPrediction:
        task_type, confidence = find_task(
            intent_input.instruction, intent_input.has_document, intent_input.mode
        )
        return IntentPrediction(
            task_type=task_type,
            task_confidence=confidence,
            slots=(
                *(_expression_meaning(e, intent_input) for e in intent_input.expressions),
                *(_slot_value(spec, intent_input) for spec in catalog.tasks()[task_type].slots),
                *(_fact(slot, intent_input) for slot in _facts(task_type, intent_input)),
            ),
        )


def _expression_meaning(expression: str, intent_input: IntentInput) -> SlotPrediction:
    memories = [m for m in intent_input.relevant_memory if m.item.expression == expression]
    slot = expression_slot(expression)
    return _from_memory(slot, memories) or _unknown(slot)


def _facts(task_type: str, intent_input: IntentInput) -> list[str]:
    """날짜, 장소처럼 조건 목록에는 없고 새 글을 쓸 때만 묻는 것."""
    if task_type != catalog.WRITING:
        return []
    plan = catalog.interview()
    names = catalog.tasks()[task_type].slot_names
    situation = plan.situation(intent_input.instruction, intent_input.document_type)
    asks = [*(situation.asks if situation else ()), *plan.kind(intent_input.document_type).asks]
    return [slot for slot in dict.fromkeys(asks) if slot not in names]


def _fact(slot: str, intent_input: IntentInput) -> SlotPrediction:
    memories = [m for m in intent_input.relevant_memory if m.item.slot == slot]
    return _reuse(slot, memories, intent_input) or _unknown(slot)


def _reuse(
    slot: str, memories: list[RetrievedMemory], intent_input: IntentInput
) -> SlotPrediction | None:
    """이어 쓰는 요청이 아니면, 앞 글에서 정한 값을 그대로 쓰지 않고 후보로만 보여준다."""
    prediction = _from_memory(slot, memories)
    writes_anew = intent_input.mode is PromptMode.GENERATE and not FOLLOWUP.search(
        intent_input.instruction
    )
    if prediction is None or not writes_anew:
        return prediction
    return prediction.model_copy(update={"confidence": min(prediction.confidence, UNSURE)})


def _slot_value(spec: SlotSpec, intent_input: IntentInput) -> SlotPrediction:
    slot = spec.name
    # 현재 요청에서 명시한 조건이 메모리보다 항상 우선한다.
    if value := intent_input.explicit_slots.get(slot):
        return _predict(slot, value, EXPLICIT, Evidence(source=EvidenceSource.REQUEST, text=value))
    asks_topic = catalog.TOPIC in catalog.interview().kind(intent_input.document_type).asks
    if slot == catalog.TOPIC and asks_topic and (topic := _guess_topic(intent_input)):
        return _predict(slot, topic, GUESSED, Evidence(source=EvidenceSource.REQUEST, text=topic))
    memories = [
        m for m in intent_input.relevant_memory if m.item.slot == slot and not m.item.expression
    ]
    if slot in (catalog.TOPIC, catalog.DETAILS) and not FOLLOWUP.search(intent_input.instruction):
        memories = []  # 같은 대화라도 새 글에 앞 글의 내용을 넣지 않는다.
    if prediction := _reuse(slot, memories, intent_input):
        return prediction
    if slot == "말투" and spec.from_document and (tone := intent_input.document_tone):
        return _predict(slot, tone, GUESSED, Evidence(source=EvidenceSource.DOCUMENT, text=tone))
    return _unknown(slot)


def _from_memory(slot: str, memories: list[RetrievedMemory]) -> SlotPrediction | None:
    if not memories:
        return None
    # 확인된 메모리를 먼저 보고, 그 안에서는 메모리 파트가 정한 관련도 순서를 따른다.
    best = max(memories, key=lambda m: (m.item.user_confirmed, m.relevance))
    conflict = any(
        m.item.value != best.item.value
        and m.item.user_confirmed
        and m.relevance >= best.relevance
        for m in memories
    )
    confidence = best.relevance
    if conflict or not best.item.user_confirmed:
        confidence = min(confidence, UNSURE)
    evidence = Evidence(
        source=EvidenceSource.MEMORY, text=best.item.source_text, memory_id=best.item.id
    )
    return _predict(slot, best.item.value, confidence, evidence)


def _guess_topic(intent_input: IntentInput) -> str | None:
    """문서 이름이나 "글" 바로 앞의 말을 주제로 짐작한다. 예: "기후 변화 보고서 써줘" -> 기후 변화."""
    if intent_input.document_type is None:
        names = r"\s글(?=\s|을|$)"
    else:
        words = catalog.document_types()[intent_input.document_type]
        names = "|".join(map(re.escape, words))
    instruction = intent_input.instruction
    for vague in find_expressions(instruction):
        blank = " " * (vague.end - vague.start)
        instruction = instruction[: vague.start] + blank + instruction[vague.end :]
    found = list(re.finditer(names, instruction))
    if not found:
        return None
    before = re.split(r"[,.\n]", instruction[: found[-1].start()])[-1]
    topic = clean_topic(before + " ")
    words = topic.split()
    for index in range(len(words) - 1, -1, -1):
        if _NOT_NOUN.search(words[index]):
            words = words[index + 1 :]
            break
    return " ".join(words) if any(word not in _NOT_TOPIC for word in words) else None


def _predict(slot: str, value: str, confidence: float, evidence: Evidence) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=value, confidence=confidence, evidence=(evidence,))


def _unknown(slot: str) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=None, confidence=0)
