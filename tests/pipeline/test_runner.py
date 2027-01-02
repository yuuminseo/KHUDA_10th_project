import time

import pytest

from promptfit.contracts.memory import MemoryDraft, MemoryKind
from promptfit.contracts.pipeline import (
    Action,
    Answer,
    EvidenceSource,
    NeedsAnswer,
    PromptRequest,
    TargetModel,
)
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "기후 변화의 영향\n\n기온이 오르고 있다. 농업 생산량이 줄어든 것으로 나타났다."
FULL = "교수님께 A4 2장으로 제출할 보고서야. 문장 표현까지 고쳐줘"


@pytest.fixture
def store():
    return InMemoryStore()


@pytest.fixture
def pipeline(store):
    return PromptPipeline(store)


def request(instruction, **fields):
    fields = {"user_id": "u1", "conversation_id": "c1", "target_model": TargetModel.GPT, **fields}
    return PromptRequest(instruction=instruction, **fields)


def by_slot(result):
    return {d.slot: d for d in result.decisions}


def answer(pipeline, pending, value):
    """모호한 표현의 뜻을 물었으면 그 질문에, 아니면 첫 질문에 답한다."""
    question = next((q for q in pending.questions if q.expression), pending.question)
    return pipeline.resume(pending, Answer(slot=question.slot, value=value))


def test_complete_instruction_needs_no_question(pipeline):
    result = pipeline.run(request(FULL, document=DOCUMENT))
    assert result.status == "completed"
    assert result.issues == ()
    decisions = by_slot(result)
    assert (decisions["수정 범위"].action, decisions["수정 범위"].value) == (Action.CONFIRM, "문장 표현까지")
    assert decisions["출력 형식"].evidence[0].source is EvidenceSource.DEFAULT
    assert "- 분량을 다음에 맞춥니다: A4 2장" in result.prompt
    assert result.unresolved_slots == ()


def test_use_case_1_asks_meaning_once_then_remembers(pipeline):
    pending = pipeline.run(request("목차 깔끔하게 고쳐줘", document=DOCUMENT))
    assert isinstance(pending, NeedsAnswer)
    question = next(q for q in pending.questions if q.expression)
    assert question.expression == "깔끔하게"
    assert "꾸밈말과 빈말을 빼서" in question.options

    done = pipeline.resume(pending, Answer(slot=question.slot, value="꾸밈말과 빈말을 빼서"))
    assert "- '매우', '정말' 같은 꾸밈말과" in done.prompt
    assert done.revised_instruction == "목차 꾸밈말과 빈말을 빼서 고쳐줘"
    assert done.request.instruction == "목차 깔끔하게 고쳐줘"

    # 같은 대화에서는 다시 묻지 않는다.
    later = pipeline.run(request(FULL + ". 깔끔한 글로", document=DOCUMENT))
    assert later.status == "completed"
    meaning = by_slot(later)["표현:깔끔하게"]
    assert (meaning.action, meaning.value) == (Action.INFER, "꾸밈말과 빈말을 빼서")
    # 저장하겠다고 하지 않았으므로 다른 대화에서는 다시 묻는다.
    other = pipeline.run(request(FULL + ". 깔끔한 글로", document=DOCUMENT, conversation_id="c2"))
    assert "표현:깔끔하게" in [q.slot for q in other.questions]


def test_scope_then_vague_words_when_revising(pipeline):
    pending = pipeline.run(request("깔끔하고 자세하게 고쳐줘", document=DOCUMENT))
    slots = [q.slot for q in pending.questions]
    assert slots == ["수정 범위", "표현:깔끔하게", "표현:자세하게"]


def test_short_followup_reuses_conditions_of_same_conversation_only(pipeline):
    pipeline.run(request(FULL, document=DOCUMENT))
    followup = pipeline.run(request("결론만 다시 고쳐줘", document=DOCUMENT))
    assert followup.status == "completed"
    assert by_slot(followup)["분량"].evidence[0].source is EvidenceSource.MEMORY
    assert by_slot(followup)["수정 범위"].value == "문장 표현까지"
    other = request("결론만 다시 고쳐줘", document=DOCUMENT, conversation_id="c2")
    assert pipeline.run(other).status == "needs_answer"
    assert pipeline.run(request("결론만 다시 고쳐줘", document=DOCUMENT, user_id="u2")).status == "needs_answer"


def test_current_request_beats_memory_and_updates_it(pipeline):
    pipeline.run(request(FULL, document=DOCUMENT))
    changed = pipeline.run(request("A4 5장으로 다시 고쳐줘", document=DOCUMENT))
    assert (by_slot(changed)["분량"].action, by_slot(changed)["분량"].value) == (
        Action.CONFIRM,
        "A4 5장",
    )


def test_use_memory_false_neither_reads_nor_writes(pipeline, store):
    text = f"{DOCUMENT}\n\n깔끔하게 고쳐줘"
    done = answer(pipeline, pipeline.run(request(text, use_memory=False)), "표로 정리")
    assert done.status == "completed"
    assert store._items == {}
    answer(pipeline, pipeline.run(request(text)), "표로 정리")
    assert pipeline.run(request(text, use_memory=False)).status == "needs_answer"


def test_unconfirmed_memory_is_only_a_candidate(pipeline, store):
    store.save(
        MemoryDraft(
            user_id="u1",
            kind=MemoryKind.HABIT,
            slot="표현:깔끔하게",
            value="긴 문장을 나눠서",
            source_text="문장을 짧게 해 줘",
            expression="깔끔하게",
            user_confirmed=False,
        )
    )
    pending = pipeline.run(request("깔끔하게 고쳐줘", document=DOCUMENT))
    question = next(q for q in pending.questions if q.expression)
    assert question.options[0] == "긴 문장을 나눠서"


def test_document_is_included_and_its_tone_inferred(pipeline):
    document = "첫 문단입니다.\n\n비용은 $100이고 $conditions 는 그대로 둡니다."
    result = pipeline.run(request(FULL, document=document))
    assert document in result.prompt
    assert by_slot(result)["말투"].value == "~습니다 체"
    assert result.issues == ()


def test_other_kinds_of_task_are_flagged(pipeline):
    result = answer(pipeline, pipeline.run(request("이거 번역", document=DOCUMENT)), "맞춤법만")
    assert result.task_confidence < 1
    assert any("작업 유형" in issue.message for issue in result.issues)


def test_answer_must_match_question(pipeline):
    pending = pipeline.run(request("이 보고서 고쳐줘", document=DOCUMENT))
    with pytest.raises(ValueError):
        pipeline.resume(pending, Answer(slot="장소", value="학생회관"))


def test_faster_than_one_second(pipeline):
    document = "이 문장은 길이를 늘리기 위한 문장이다. " * 2000
    start = time.perf_counter()
    pipeline.run(request(FULL, document=document))
    assert time.perf_counter() - start < 1


# --- 원본 문서와 지시문이 함께 들어오는 기본 형태 ---


def test_document_and_instruction_in_one_prompt(pipeline):
    """파이프라인 문서의 예시: 답하지 않은 조건은 원본과 기본값으로 정한다."""
    pending = pipeline.run(request(f"{DOCUMENT}\n\n이 보고서 좀 자연스럽게 다듬어 줘"))
    assert pending.task_type == "교정"
    assert [q.slot for q in pending.questions] == ["수정 범위", "표현:자연스럽게"]
    assert pending.request.document == DOCUMENT
    assert pending.request.instruction == "이 보고서 좀 자연스럽게 다듬어 줘"

    done = answer(pipeline, pending, "번역투를 고쳐서")
    decisions = by_slot(done)
    assert decisions["말투"].value == "~다 체"
    assert decisions["말투"].evidence[0].source is EvidenceSource.DOCUMENT
    assert decisions["분량"].value == "원문과 비슷하게"
    assert decisions["수정 범위"].evidence[0].source is EvidenceSource.DEFAULT
    assert "한국어 보고서 교정 전문가" in done.prompt
    assert DOCUMENT in done.prompt
    assert done.issues == ()


@pytest.mark.parametrize("target", TargetModel)
@pytest.mark.parametrize(
    ("instruction", "task_type"),
    [
        ("맞춤법만 고쳐줘", "교정"),
        ("위 글 3줄로 요약해줘", "요약"),
        ("좀 더 전문적으로 바꿔 줘", "어조 변환"),
    ],
)
def test_editing_prompts_are_complete(pipeline, target, instruction, task_type):
    result = pipeline.run(request(f"{DOCUMENT}\n\n{instruction}", target_model=target))
    assert (result.status, result.task_type, result.issues) == ("completed", task_type, ())
    assert DOCUMENT in result.prompt and instruction in result.prompt
    assert "$" not in result.prompt


def test_document_words_are_not_read_as_conditions(pipeline):
    document = "신입사원을 대상으로 A4 2장으로 요약해 발표한 자료이다. 말투는 존댓말로 했다."
    pending = pipeline.run(request(f"{document}\n\n이 글 다듬어 줘"))
    assert pending.task_type == "교정"
    assert set(by_slot(pending)) & {"타겟", "목적"} == set()


def test_tone_of_document_is_not_the_target_tone(pipeline):
    pending = pipeline.run(request(f"{DOCUMENT}\n\n이 글 말투 좀 바꿔줘"))
    assert (pending.task_type, pending.question.slot) == ("어조 변환", "말투")


def test_expression_then_scope_are_learned_one_by_one(pipeline):
    text = f"{DOCUMENT}\n\n이 보고서 자연스럽게 다듬어 줘"
    answer(pipeline, pipeline.run(request(text)), "번역투를 고쳐서")
    second = pipeline.run(request(text))
    assert [q.slot for q in second.questions] == ["수정 범위"]
    answer(pipeline, second, "문단 구성까지")
    third = pipeline.run(request(text))
    assert third.status == "completed"
    assert by_slot(third)["수정 범위"].value == "문단 구성까지"
    assert third.revised_instruction == "이 보고서 번역투를 고쳐서 다듬어 줘"


def test_expression_outside_dictionary_is_asked_openly_and_remembered(pipeline):
    text = f"{DOCUMENT}\n\n이 글 몽글몽글하게 고쳐줘"
    pending = pipeline.run(request(text))
    asked = pending.questions[-1]
    assert (asked.expression, asked.options) == ("몽글몽글하게", ())
    done = answer(pipeline, pending, "부드러운 단어로")
    assert done.revised_instruction == "이 글 몽글몽글하게(부드러운 단어로) 고쳐줘"
    later = pipeline.run(request(text))
    assert by_slot(later)["표현:몽글몽글하게"].value == "부드러운 단어로"


def test_missing_document_is_reported(pipeline):
    result = answer(pipeline, pipeline.run(request("이 글 다듬어줘")), "맞춤법만")
    assert any("원본 문서" in issue.message for issue in result.issues)


def test_long_text_without_instruction_or_punctuation_is_fast(pipeline):
    start = time.perf_counter()
    pipeline.run(request("가나다 라마바 " * 1000))
    assert time.perf_counter() - start < 1


MAIL = "안녕하세요. 과제를 못 냈어요.\n\n이번 주 금요일까지 내도 되나요?"


@pytest.mark.parametrize(
    ("instruction", "meaning", "dropped"),
    [
        ("맞춤법만 고쳐줘", None, {"말투"}),  # 문장 끝을 통일하면 표현까지 바뀐다
        ("예의 있게 고쳐줘", "높임 표현을 맞춰서", {"말투"}),
        ("깔끔하게 고쳐줘", "꾸밈말과 빈말을 빼서", {"분량"}),
        ("자연스럽게 고쳐줘", "번역투를 고쳐서", set()),
    ],
)
def test_guesses_against_the_request_are_dropped(pipeline, instruction, meaning, dropped):
    result = pipeline.run(request(f"{MAIL}\n\n{instruction}"))
    if meaning:
        result = answer(pipeline, result, meaning)
    assert {"말투", "분량"} - by_slot(result).keys() == dropped


def test_form_expression_offers_the_document_form(pipeline):
    """글 종류를 알면 "무난하게"의 기본 양식 후보 대신 그 글의 양식을 보여 준다."""
    pending = pipeline.run(request("이 공지문 무난하게 고쳐줘", document=DOCUMENT))
    question = next(q for q in pending.questions if q.expression == "무난하게")
    assert "공지 양식에 맞춰서" in question.options
    assert "글 종류의 기본 양식대로" not in question.options
    done = pipeline.resume(pending, Answer(slot=question.slot, value="공지 양식에 맞춰서"))
    assert done.revised_instruction == "이 공지문 공지 양식에 맞춰서 고쳐줘"
    assert "제목, 알리는 내용 한 문장, 일시" in done.prompt
