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

FULL = "교수님께 제출할 기후 변화에 대한 보고서를 A4 2장으로 써줘"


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
    result = pipeline.run(request(FULL))
    assert result.status == "completed"
    assert result.issues == ()
    decisions = by_slot(result)
    assert (decisions["주제"].action, decisions["주제"].value) == (Action.CONFIRM, "기후 변화")
    assert decisions["말투"].evidence[0].source is EvidenceSource.DEFAULT
    assert "- 분량을 다음에 맞춥니다: A4 2장" in result.prompt
    assert result.unresolved_slots == ()


def test_use_case_1_asks_meaning_once_then_remembers(pipeline):
    pending = pipeline.run(request("목차 깔끔하게 작성"))
    assert isinstance(pending, NeedsAnswer)
    question = next(q for q in pending.questions if q.expression)
    assert question.expression == "깔끔하게"
    assert "군더더기 없이" in question.options

    done = pipeline.resume(pending, Answer(slot=question.slot, value="군더더기 없이"))
    assert "- 중복되는 말과 불필요한 수식어를 덜어 냅니다." in done.prompt
    assert done.revised_instruction == "목차 군더더기 없이 작성"
    assert done.request.instruction == "목차 깔끔하게 작성"

    # 같은 대화에서는 다시 묻지 않는다.
    later = pipeline.run(request(FULL + ". 깔끔한 글로"))
    assert later.status == "completed"
    meaning = by_slot(later)["표현:깔끔하게"]
    assert (meaning.action, meaning.value) == (Action.INFER, "군더더기 없이")
    # 저장하겠다고 하지 않았으므로 다른 대화에서는 다시 묻는다.
    other = pipeline.run(request(FULL + ". 깔끔한 글로", conversation_id="c2"))
    assert "표현:깔끔하게" in [q.slot for q in other.questions]


def test_every_vague_word_is_asked_once_when_writing(pipeline):
    pending = pipeline.run(request("깔끔하고 깔끔하게, 자세히 보고서 써줘"))
    slots = [q.slot for q in pending.questions]
    assert slots == ["주제", "타겟", "핵심 내용", "표현:깔끔하게", "표현:자세하게", "분량"]
    done = pipeline.resume(pending, Answer(slot="표현:깔끔하게", value="문장을 짧게"))
    assert done.status == "completed"
    assert "표현:자세하게" in done.unresolved_slots


def test_scope_then_vague_words_when_revising(pipeline):
    pending = pipeline.run(request("깔끔하고 자세하게 고쳐줘", document=DOCUMENT))
    slots = [q.slot for q in pending.questions]
    assert slots == ["수정 범위", "표현:깔끔하게", "표현:자세하게"]


def test_missing_topic_is_open_question(pipeline):
    pending = pipeline.run(request("이번 과제 보고서 써줘"))
    assert (pending.question.slot, pending.question.options) == ("주제", ())


def test_topic_before_document_name_is_inferred_not_confirmed(pipeline):
    pending = pipeline.run(request("기후 변화 보고서 써줘"))
    topic = by_slot(pending)["주제"]
    assert (topic.action, topic.value) == (Action.INFER, "기후 변화")
    assert pending.question.slot == "타겟"


@pytest.mark.parametrize(
    ("instruction", "topic"),
    [
        ("삼성전자 지원할 때 쓸 자기소개서 써줘", None),
        ("팀장님께 보낼 이메일 써줘", None),
        ("회의 내용을 바탕으로 주간 보고서 써줘", None),
        ("내가 쓴 글을 참고해서 비슷한 말투로 에세이 써줘", None),
        ("좋은 글 써줘", None),
        ("신입생 대상 동아리 홍보 글 써줘", "동아리 홍보"),
        ("블로그에 올릴 제주도 여행 후기 써줘", "제주도 여행"),
        ("환경 보호를 위한 실천 방안 보고서 써줘", "환경 보호를 위한 실천 방안"),
        ("청소년의 역할 변화 보고서 써줘", "청소년의 역할 변화"),
        ("제주도 여행을 블로그 글로 써줘", "제주도 여행"),
        ("기후 변화를 보고서로 써줘", "기후 변화"),
        ("우리 마을 블로그 글 써줘", "우리 마을"),
        ("할머니와 보낸 여름 이야기를 에세이로 써줘", "할머니와 보낸 여름 이야기"),
        ("도서관 자리를 못 잡은 날 이야기를 에세이로 써줘", "도서관 자리를 못 잡은 날 이야기"),
        ("재미있는 이야기를 블로그 글로 써줘", None),
    ],
)
def test_guessed_topic(pipeline, instruction, topic):
    decision = by_slot(pipeline.run(request(instruction))).get("주제")
    assert (decision.value if decision else None) == topic


def test_guessed_topic_is_remembered_in_conversation(pipeline):
    pipeline.run(request("교수님께 제출할 기후 변화 보고서 A4 2장으로 써줘"))
    followup = pipeline.run(request("결론만 다시 써줘"))
    assert followup.status == "completed"
    assert by_slot(followup)["주제"].value == "기후 변화"


def test_short_followup_reuses_conditions_of_same_conversation_only(pipeline):
    pipeline.run(request(FULL))
    followup = pipeline.run(request("결론 다시 써줘"))
    assert followup.status == "completed"
    assert by_slot(followup)["분량"].evidence[0].source is EvidenceSource.MEMORY
    assert "- 읽는 사람은 교수님입니다." in followup.prompt
    assert pipeline.run(request("결론 다시 써줘", conversation_id="c2")).status == "needs_answer"
    assert pipeline.run(request("결론 다시 써줘", user_id="u2")).status == "needs_answer"


def test_current_request_beats_memory_and_updates_it(pipeline):
    pipeline.run(request(FULL))
    changed = pipeline.run(request("A4 5장으로 다시 써줘"))
    assert (by_slot(changed)["분량"].action, by_slot(changed)["분량"].value) == (
        Action.CONFIRM,
        "A4 5장",
    )


def test_use_memory_false_neither_reads_nor_writes(pipeline, store):
    done = answer(pipeline, pipeline.run(request("깔끔하게 써줘", use_memory=False)), "표로 정리")
    assert done.status == "completed"
    assert store._items == {}
    answer(pipeline, pipeline.run(request("깔끔하게 써줘")), "표로 정리")
    assert pipeline.run(request("깔끔하게 써줘", use_memory=False)).status == "needs_answer"


def test_unconfirmed_memory_is_only_a_candidate(pipeline, store):
    store.save(
        MemoryDraft(
            user_id="u1",
            kind=MemoryKind.HABIT,
            slot="타겟",
            value="고등학생",
            source_text="고등학생이 읽을 거야",
            user_confirmed=False,
        )
    )
    pending = pipeline.run(request("기후 변화에 대한 보고서 써줘"))
    assert pending.question.slot == "타겟"
    assert pending.question.options[0] == "고등학생"


def test_document_is_included_and_its_tone_inferred(pipeline):
    document = "첫 문단입니다.\n\n비용은 $100이고 $conditions 는 그대로 둡니다."
    result = pipeline.run(request(FULL, document=document))
    assert document in result.prompt
    assert by_slot(result)["말투"].value == "~습니다 체"
    assert result.issues == ()


@pytest.mark.parametrize("target", TargetModel)
def test_every_template_has_all_conditions_and_no_empty_document(pipeline, target):
    result = pipeline.run(request(FULL, target_model=target))
    assert result.issues == ()
    assert "# 원본 문서" not in result.prompt and "<document>" not in result.prompt
    assert "$" not in result.prompt


def test_other_kinds_of_task_are_flagged(pipeline):
    result = answer(pipeline, pipeline.run(request("이거 번역")), "영어 기사")
    assert result.task_confidence < 1
    assert any("작업 유형" in issue.message for issue in result.issues)


def test_answer_must_match_question(pipeline):
    pending = pipeline.run(request("보고서 써줘"))
    with pytest.raises(ValueError):
        pipeline.resume(pending, Answer(slot="장소", value="학생회관"))


def test_faster_than_one_second(pipeline):
    document = "이 문장은 길이를 늘리기 위한 문장이다. " * 2000
    start = time.perf_counter()
    pipeline.run(request(FULL, document=document))
    assert time.perf_counter() - start < 1


# --- 원본 문서와 지시문이 함께 들어오는 기본 형태 ---

DOCUMENT = "기후 변화의 영향\n\n기온이 오르고 있다. 농업 생산량이 줄어든 것으로 나타났다."


def test_document_and_instruction_in_one_prompt(pipeline):
    """파이프라인 문서의 예시: 답하지 않은 조건은 원본과 기본값으로 정한다."""
    pending = pipeline.run(request(f"{DOCUMENT}\n\n이 보고서 좀 자연스럽게 다듬어 줘"))
    assert pending.task_type == "교정"
    assert [q.slot for q in pending.questions] == ["수정 범위", "표현:자연스럽게"]
    assert pending.request.document == DOCUMENT
    assert pending.request.instruction == "이 보고서 좀 자연스럽게 다듬어 줘"

    done = answer(pipeline, pending, "번역투와 어색한 표현 없이")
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
    answer(pipeline, pipeline.run(request(text)), "번역투와 어색한 표현 없이")
    second = pipeline.run(request(text))
    assert [q.slot for q in second.questions] == ["수정 범위"]
    answer(pipeline, second, "문단 구성까지")
    third = pipeline.run(request(text))
    assert third.status == "completed"
    assert by_slot(third)["수정 범위"].value == "문단 구성까지"
    assert third.revised_instruction == "이 보고서 번역투와 어색한 표현 없이 다듬어 줘"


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


def test_document_as_source_for_new_text(pipeline):
    result = pipeline.run(request(f"{DOCUMENT}\n\n이 자료를 바탕으로 보고서 써줘"))
    assert (result.task_type, result.request.document) == ("작성", DOCUMENT)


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
        ("깔끔하게 고쳐줘", "군더더기 없이", {"분량"}),
        ("자연스럽게 고쳐줘", "번역투와 어색한 표현 없이", set()),
    ],
)
def test_guesses_against_the_request_are_dropped(pipeline, instruction, meaning, dropped):
    result = pipeline.run(request(f"{MAIL}\n\n{instruction}"))
    if meaning:
        result = answer(pipeline, result, meaning)
    assert {"말투", "분량"} - by_slot(result).keys() == dropped
