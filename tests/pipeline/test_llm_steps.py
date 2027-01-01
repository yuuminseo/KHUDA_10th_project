"""유형 분류와 의도 판단에서 LLM의 답을 어디까지 믿는지 확인한다. 실제 모델의 품질은 확인하지 않는다."""

import json
import re
import time

import pytest

from promptfit.contracts.memory import TemplateKeyword
from promptfit.contracts.pipeline import Action, EvidenceSource, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog, ollama
from promptfit.pipeline.analysis import find_document_type
from promptfit.pipeline.classify import OllamaClassifier
from promptfit.pipeline.intent.llm import OllamaIntentJudge
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "비밀 문서 본문이다. 기온이 오르고 있다."


@pytest.fixture
def llm(monkeypatch):
    """ollama.chat을 대신한다. answer에 답을, calls에 받은 글을 담는다."""

    class Fake:
        answer = {}
        calls = []

        def chat(self, url, model, system, user, **options):
            self.calls.append((user, options))
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer if isinstance(self.answer, str) else json.dumps(self.answer)

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(ollama, "chat", fake.chat)
    return fake


def run(instruction, document=None, **fields):
    request = PromptRequest(
        user_id="u1", instruction=instruction, document=document, target_model="claude", **fields
    )
    return PromptPipeline(InMemoryStore(), judge=OllamaIntentJudge()).run(request)


def decisions(result):
    return {d.slot: d for d in result.decisions}


def test_confirm_skips_the_question_infer_only_recommends(llm):
    text = "이 글 깔끔하게 고쳐줘"
    llm.answer = {"1": "CONFIRM 3", "2": "INFER 2"}
    result = run(text, DOCUMENT)
    meaning = decisions(result)["표현:깔끔하게"]
    assert (meaning.action, meaning.value) == (Action.INFER, "표로 정리")
    assert meaning.evidence[0].source is EvidenceSource.LLM
    # 수정 범위는 잘못 짐작하면 안 되므로 묻되, 짐작한 값을 먼저 보여준다.
    assert [q.slot for q in result.questions] == ["수정 범위"]
    assert result.question.options[0] == "문장 표현까지"

    llm.answer = {"1": "ASK", "2": "ASK"}
    assert [q.slot for q in run(text, DOCUMENT).questions] == ["수정 범위", "표현:깔끔하게"]


def test_taste_of_new_text_can_be_inferred_but_facts_are_asked(llm):
    text = "동아리 회의 일정 잡는 메일 써줘"
    llm.answer = {"1": "INFER 3", "2": "ASK", "3": "INFER 3"}
    result = run(text, mode="generate")
    sent = llm.calls[0][0]
    assert "누구에게" in sent and "날짜는 언제" not in sent
    found = decisions(result)
    assert (found["타겟"].value, found["분위기"].value) == ("함께 일하는 동료", "가볍고 친근하게")
    assert [q.slot for q in result.questions] == ["날짜", "시간", "장소", "보내는 사람", "분량"]


def test_requested_conditions_are_not_sent_or_changed(llm):
    llm.answer = {"1": "INFER 1"}
    result = run("이 글 3줄로 요약해줘", DOCUMENT)
    assert llm.calls == []
    assert decisions(result)["분량"].value == "3줄"


@pytest.mark.parametrize(
    "answer",
    [{"1": "CONFIRM 9", "2": "ASK"}, {"1": "ASK"}, "JSON이 아닌 답", "[]", OSError("꺼짐")],
)
def test_bad_answers_fall_back_to_rules(llm, answer):
    llm.answer = answer
    result = run("이 글 깔끔하게 고쳐줘", DOCUMENT)
    assert [q.slot for q in result.questions] == ["수정 범위", "표현:깔끔하게"]


def test_judge_does_not_send_the_document(llm):
    llm.answer = {"1": "ASK", "2": "ASK"}
    run("이 글 깔끔하게 고쳐줘", DOCUMENT)
    assert llm.calls and "비밀" not in llm.calls[0][0]


def test_classifier_picks_from_the_list(llm):
    llm.answer = {"선택": "일기"}
    classifier = OllamaClassifier()
    assert classifier.document_type("하루를 글로 남기고 싶어", "가" * 5000) == "일기"
    sent, options = llm.calls[0]
    assert len(sent) < 1000  # 원본은 앞부분만 보낸다
    assert options["format"]["properties"]["선택"]["enum"] == [*catalog.document_types(), "없음"]
    llm.answer = {"선택": "없음"}
    assert classifier.document_type("써줘", None) is None
    assert classifier.keyword("써줘", [TemplateKeyword(keyword="수업 요약")]) is None
    llm.answer = {"선택": "없는 유형"}
    with pytest.raises(ollama.LLMUnavailable):
        classifier.document_type("써줘", None)


def test_time_limit_covers_all_calls(monkeypatch):
    seen = []

    class Opener:
        def open(self, request, timeout):
            seen.append(timeout)
            raise TimeoutError

    monkeypatch.setattr(ollama.urllib.request, "build_opener", lambda *_: Opener())

    def call():
        with pytest.raises(OSError):
            ollama.chat("http://x", "m", "s", "u", limit=1, timeout=100)

    with ollama.time_limit(0.05):
        call()
        time.sleep(0.06)
        call()  # 남은 시간이 없으면 부르지 않는다
    call()
    assert len(seen) == 2 and seen[0] <= 0.05 and seen[1] == 100


@pytest.mark.parametrize(
    ("instruction", "kind"),
    [
        ("오늘 있었던 일로 일기 써줘", "일기"),
        ("단편 소설 써줘", "소설"),
        ("이 글 소설처럼 고쳐줘", None),
        ("논문처럼 보고서 써줘", "보고서"),
        ("내일 일기예보 정리해줘", None),
        ("소설 읽고 독후감 써줘", "에세이"),
    ],
)
def test_new_types(instruction, kind):
    assert find_document_type(instruction) == kind


def test_guides_use_real_options():
    """LLM 설명의 예시가 실제 보기와 어긋나지 않는지."""
    kinds = {*catalog.document_types(), "없음"}
    assert set(re.findall(r'"선택": "(.+?)"', catalog.guide("document_type"))) <= kinds
    assert all(m in catalog.guide("intent") for m in catalog.ambiguous_expressions()["깔끔하게"].meanings)
