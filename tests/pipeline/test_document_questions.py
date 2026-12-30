"""원본 글을 읽고, 그 글에서 사용자가 정해야 할 점만 묻는지 확인한다."""

import pytest

from promptfit.contracts.answer import AnswerCheckRequest
from promptfit.contracts.pipeline import Answer, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline.answer_check import check_answer
from promptfit.pipeline.runner import PromptPipeline

DRAFT = """도서관 자리 조사

솔직히 나도 자리가 없어서 그냥 나온 적 있음. 자리는 다 합쳐서 420석이다.

짐만 있는 자리가 97석, 앉은 사람은 281명, 돌아간 적 있다는 사람은 68%였다.

자리를 맡아놓고 안 쓰는게 문제인 것 같다. 자동으로 반납되게 하는게 나을 것 같다."""
ASK = "교수님께 제출할 보고서인데 문단 구성까지 깔끔하게 고쳐줘"


def run(instruction=ASK, document=DRAFT, pipeline=None):
    pipeline = pipeline or PromptPipeline(InMemoryStore())
    return pipeline.run(
        PromptRequest(
            user_id="u",
            conversation_id="c",
            instruction=instruction,
            document=document,
            target_model="claude",
            mode="revise",
        )
    )


def slots(result):
    return [q.slot for q in result.questions] if result.status == "needs_answer" else []


def test_asks_what_only_the_writer_can_decide():
    pending = run()
    assert slots(pending) == ["표현:깔끔하게", "제출 조건", "개인 경험", "표", "주장의 세기"]
    quotes = {q.slot: q.quote for q in pending.questions}
    assert quotes["개인 경험"] == "솔직히 나도 자리가 없어서 그냥 나온 적 있음."
    assert "97석" in quotes["표"]
    assert quotes["제출 조건"] is None
    assert "표로 정리" not in pending.question.options  # 바로 뒤에서 따로 묻는다


@pytest.mark.parametrize(
    ("instruction", "document", "missing"),
    [
        ("이 에세이 문단 구성까지 고쳐줘", DRAFT, {"개인 경험", "표", "주장의 세기"}),
        ("표 없이 고쳐줘. 과제 보고서야", DRAFT, {"표"}),
        ("A4 2장으로 제출할 보고서야. 고쳐줘", DRAFT, {"제출 조건"}),
        ("이 보고서 고쳐줘", "기온이 오르고 있다. 늘어나는 피해를 조사했다.", {"개인 경험", "표", "주장의 세기", "제출 조건"}),
        ("이 보고서 맞춤법만 고쳐줘", DRAFT, {"개인 경험", "표", "주장의 세기"}),
    ],
)
def test_does_not_ask_what_does_not_apply(instruction, document, missing):
    assert not missing & set(slots(run(instruction, document)))


def test_answers_become_directives():
    pipeline = PromptPipeline(InMemoryStore())
    done = pipeline.resume(
        run(pipeline=pipeline),
        Answer(slot="제출 조건", value="700자 이내, 참고문헌 포함"),
        Answer(slot="개인 경험", value="빼기"),
        Answer(slot="표", value="표로 정리"),
    )
    directives = done.prompt.split("<instructions>")[1]
    assert "700자 이내, 참고문헌 포함" in directives
    assert "개인 경험과 감상은 뺍니다" in directives
    assert "표로 정리하고" in directives
    assert "핵심 표현을 최대한 유지" not in done.prompt
    assert "분량은 원문과 비슷하게" not in done.prompt
    assert "주장의 세기" not in done.unresolved_slots  # 건너뛴 질문은 빈칸으로 남기지 않는다
    assert done.issues == ()


def test_spelling_only_ends_the_questions():
    pipeline = PromptPipeline(InMemoryStore())
    pending = run("이 보고서 깔끔하게 고쳐줘", pipeline=pipeline)
    assert pending.question.final_options == ("맞춤법만",)
    done = pipeline.resume(pending, Answer(slot="수정 범위", value="맞춤법만"))
    assert done.unresolved_slots == ()
    assert "표현은 새로" not in done.prompt


def test_previous_choice_is_only_a_candidate_for_the_next_document():
    pipeline = PromptPipeline(InMemoryStore())
    pipeline.resume(run(pipeline=pipeline), Answer(slot="개인 경험", value="남기기"))
    again = next(q for q in run(pipeline=pipeline).questions if q.slot == "개인 경험")
    assert again.options[0] == "남기기"


def test_written_length_is_checked():
    def messages(condition):
        request = AnswerCheckRequest(
            document="가" * 50, answer="가" * 50, conditions={"제출 조건": condition}
        )
        return [f.message for f in check_answer(request).findings]

    assert any("분량" in m for m in messages("30자 이내, 참고문헌 포함"))
    assert not any("분량" in m for m in messages("결론은 두 문장, A4 1장"))
