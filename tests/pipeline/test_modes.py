"""글 생성과 원문 수정이 서로 다른 질문과 프롬프트를 만드는지 확인한다."""

import pytest

from promptfit.contracts.pipeline import Answer, NeedsAnswer, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "기후 변화의 영향\n\n기온이 오르고 있다. 농업 생산량이 줄어든 것으로 나타났다."


def run(instruction, mode="generate", pipeline=None, model="claude"):
    return (pipeline or PromptPipeline(InMemoryStore())).run(
        PromptRequest(
            user_id="u1",
            conversation_id="c1",
            instruction=instruction,
            target_model=model,
            mode=mode,
        )
    )


def finish(instruction, value="김하늘, 독감", mode="generate", model="claude"):
    pipeline = PromptPipeline(InMemoryStore())
    result = run(instruction, mode, pipeline, model)
    if isinstance(result, NeedsAnswer):
        result = pipeline.resume(result, Answer(slot=result.question.slot, value=value))
    return result


def asked(instruction, pipeline=None):
    result = run(instruction, pipeline=pipeline)
    return [q.slot for q in result.questions] if isinstance(result, NeedsAnswer) else []


@pytest.mark.parametrize(
    ("instruction", "slots"),
    [
        ("동아리 회의 일정 잡는 메일 써줘", "날짜 시간 장소 타겟 보내는_사람 분위기 분량"),
        ("팀 회식 일정 잡는 카톡 써줘", "날짜 시간 장소 타겟 분위기 분량"),
        ("교수님께 과제 제출 기한 연장 부탁하는 메일 써줘", "사정 원하는_것 보내는_사람 분위기 분량"),
        ("자기소개서 깔끔하게 써줘", "지원하는_곳 경험 강조할_점 표현:깔끔하게 분량"),
        ("친구한테 약속 늦어서 사과하는 문자 써줘", "바로잡을_방법 분위기 분량"),
        ("층간소음 때문에 윗집에 남길 쪽지 써줘", "타겟 핵심_내용 분위기 분량"),
        ("기후 변화 보고서 써줘", "타겟 핵심_내용 분량"),
        ("일정한 간격으로 물 주라고 가족에게 남길 쪽지 써줘", "핵심_내용 분위기 분량"),
        ("회의 보고서 써줘", "타겟 핵심_내용 분량"),  # 회의 일정을 잡는 글이 아니다
    ],
)
def test_questions_fit_the_situation(instruction, slots):
    assert asked(instruction) == [slot.replace("_", " ") for slot in slots.split()]


def test_does_not_ask_what_is_already_written():
    slots = asked("다음 주 금요일 오후 3시 학생회관에서 회의하자고 안내 메일 써줘")
    assert not {"날짜", "시간", "장소"} & set(slots)
    slots = asked(
        "팀장님께 연차 쓴다고 메일 써줘. 1월 5일부터 7일까지고 급한 일은 김민수 대리한테 넘겨놨어"
    )
    assert not {"타겟", "핵심 내용", "주제"} & set(slots)
    assert asked("교수님께 제출할 기후 변화 보고서를 A4 2장으로 써줘") == []


def test_answers_become_facts_and_skipped_ones_stay_blank():
    pipeline = PromptPipeline(InMemoryStore())
    pending = run("동아리 회의 일정 잡는 메일 써줘", pipeline=pipeline)
    done = pipeline.resume(
        pending,
        Answer(slot="날짜", value="1월 15일 목요일"),
        Answer(slot="분위기", value="가볍고 친근하게"),
    )
    assert done.issues == ()
    assert "- 날짜: 1월 15일 목요일" in done.prompt
    assert "다음 분위기를 살립니다: 가볍고 친근하게" in done.prompt
    assert "~습니다" not in done.prompt.split("<instructions>")[1]  # 고른 분위기와 어긋나는 기본값
    assert {"시간", "장소"} <= set(done.unresolved_slots)
    assert "대괄호 빈칸으로 둡니다: [시간], [장소], [보내는 사람]" in done.prompt
    assert "본문 10문장 이내" in done.prompt  # 건너뛴 분량은 글 종류의 기본값을 쓴다


def test_every_question_can_be_skipped():
    pipeline = PromptPipeline(InMemoryStore())
    done = pipeline.resume(run("자기소개서 써줘", pipeline=pipeline))
    assert done.status == "completed"
    assert "<facts>" not in done.prompt
    assert "대괄호 빈칸으로" in done.prompt


@pytest.mark.parametrize("model", ["claude", "gpt", "gemini"])
def test_generated_prompt_has_answer_and_guidance_but_no_source(model):
    prompt = finish("교수님께 기한 연장 부탁하는 메일 써줘", model=model).prompt
    assert "김하늘, 독감" in prompt
    assert "'제목:'으로 메일 제목을" in prompt
    assert "본문 10문장 이내" in prompt
    assert not any(word in prompt for word in ("원본 문서", "원문", "수정된", "source_material", "$"))


def test_new_text_offers_previous_answers_only_as_candidates():
    pipeline = PromptPipeline(InMemoryStore())
    pending = run("동아리 회의 일정 잡는 메일 써줘", pipeline=pipeline)
    pipeline.resume(pending, Answer(slot="보내는 사람", value="회장 김하늘"))
    again = run("동아리 회의 일정 잡는 메일 써줘", pipeline=pipeline)
    sender = next(q for q in again.questions if q.slot == "보내는 사람")
    assert sender.options == ("회장 김하늘",)
    followup = run("메일 더 짧게 다시 써줘", pipeline=pipeline)
    assert followup.status == "completed"
    assert "- 보내는 사람: 회장 김하늘" in followup.prompt


def test_long_request_is_not_mistaken_for_a_source():
    text = "친구 결혼식 축사를 쓰려고 해.\n\n민수와 나는 대학교 때부터 10년 친구다. 같이 자취했다.\n\n축사 써줘"
    assert run(text).request.document is None
    material = run("다음 메모를 바탕으로 회의 보고서 써줘\n\n1월 3일 회의. 예산 350만 원 확정.")
    assert material.request.document == "1월 3일 회의. 예산 350만 원 확정."
    assert material.task_type == catalog.WRITING


def test_options_do_not_assume_a_source_when_writing():
    writing = run("친구 결혼식 축사 감동적으로 써줘")
    options = next(q.options for q in writing.questions if q.expression)
    assert options and not any("원문" in option for option in options)
    revising = run(f"{DOCUMENT}\n\n이 글 감동적으로 고쳐줘", "revise")
    assert any("원문" in option for q in revising.questions for option in q.options)


@pytest.mark.parametrize(
    ("mode", "instruction", "other"),
    [
        ("generate", "이 글 자연스럽게 다듬어줘", "원문 수정"),
        ("revise", f"{DOCUMENT}\n\n이 자료를 바탕으로 보고서 써줘", "글 생성"),
        ("generate", "기후 변화 보고서 써줘", None),
        ("revise", f"{DOCUMENT}\n\n이 글 자연스럽게 다듬어줘", None),
    ],
)
def test_points_to_the_other_mode(mode, instruction, other):
    messages = [issue.message for issue in finish(instruction, "군더더기 없이", mode).issues]
    assert messages == [] if other is None else any(f'"{other}"' in m for m in messages)


def test_revising_never_becomes_writing():
    result = finish(f"{DOCUMENT}\n\n이 보고서 다듬어서 써줘", "문장 표현까지", "revise")
    assert result.task_type == catalog.PROOFREADING
    assert "<document>" in result.prompt


@pytest.mark.parametrize(
    ("instruction", "length"),
    [("발표문 5분짜리로 써줘", "5분짜리"), ("인사말 3문장으로 써줘", "3문장"), ("10분 뒤에 낼 보고서 써줘", None)],
)
def test_length_in_minutes_and_sentences(instruction, length):
    decisions = {d.slot: d for d in run(instruction).decisions}
    chosen = decisions.get("분량")
    requested = chosen and chosen.evidence and chosen.evidence[0].source == "request"
    assert (chosen.value if requested else None) == length


def test_every_kind_is_recognised():
    kinds = set(catalog.interview().kinds) - {"*"}
    assert kinds == set(catalog.document_types())
