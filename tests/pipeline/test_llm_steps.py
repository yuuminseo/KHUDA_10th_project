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
from promptfit.pipeline.classify import _OTHERS, OllamaClassifier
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


def test_taste_of_new_text_can_be_inferred_but_facts_are_asked(llm):
    llm.answer = {"1": "함께 일하는 동료", "2": "ASK"}
    result = run("동아리 회의 일정 잡는 메일 써줘", mode="generate")
    sent = llm.calls[0][0]
    assert "누구에게" in sent and "날짜는 언제" not in sent
    target = decisions(result)["타겟"]
    assert (target.action, target.value) == (Action.INFER, "함께 일하는 동료")
    assert target.evidence[0].source is EvidenceSource.LLM
    assert [q.slot for q in result.questions] == ["날짜", "시간", "장소", "보내는 사람", "분위기", "분량"]


@pytest.mark.parametrize(("instruction", "asked"), [("메일 짧게 써줘", True), ("메일 써줘", False)])
def test_length_is_inferred_only_from_a_hint(llm, instruction, asked):
    llm.answer = "{}"
    run(instruction, mode="generate")
    assert ("어느 정도 길이" in llm.calls[0][0]) == asked


@pytest.mark.parametrize("instruction", ["이 글 깔끔하게 고쳐줘", "이 글 3줄로 요약해줘", "말투 바꿔줘"])
def test_meaning_and_scope_are_never_left_to_the_llm(llm, instruction):
    with_llm = run(instruction, DOCUMENT)
    assert llm.calls == []
    assert with_llm.status == "completed" or with_llm.questions


@pytest.mark.parametrize("answer", [{"1": "없는 선택지", "2": "ASK"}, {"1": "ASK"}, "JSON이 아닌 답", "[]", OSError("꺼짐")])
def test_bad_answers_fall_back_to_rules(llm, answer):
    llm.answer = answer
    result = run("메일 써줘", mode="generate")
    assert [q.slot for q in result.questions] == ["타겟", "보내는 사람", "핵심 내용", "분위기", "분량"]


def test_judge_does_not_send_the_document(llm):
    llm.answer = "{}"
    run("이 자료를 바탕으로 메일 써줘", DOCUMENT)
    assert llm.calls and "비밀" not in llm.calls[0][0]


def test_classifier_picks_from_the_list(llm):
    llm.answer = {"선택": "일기"}
    classifier = OllamaClassifier()
    assert classifier.document_type("하루를 글로 남기고 싶어", "가" * 5000) == "일기"
    sent, options = llm.calls[0]
    assert len(sent) < 1100  # 원본은 앞부분만 보낸다
    choices = options["format"]["properties"]["선택"]["enum"]
    assert {*catalog.document_types(), "없음"} < set(choices)
    assert all(choice in sent for choice in choices)  # 보기를 글로도 적어야 모델이 읽는다
    llm.answer = {"선택": "강의자료"}
    assert classifier.document_type("요약해줘", "세포는") is None  # 우리 목록에 없는 종류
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
    kinds = {*catalog.document_types(), *_OTHERS, "없음"}
    assert set(re.findall(r'"선택": "(.+?)"', catalog.guide("document_type"))) <= kinds
    questions = catalog.interview().questions.values()
    plans = catalog.interview().kinds.values()
    options = {"ASK", *(o for q in questions for o in q.options)}
    options |= {o for k in plans for change in k.changes.values() for o in change.get("선택지", ())}
    assert set(re.findall(r'"\d": "(.+?)"', catalog.guide("intent"))) <= options
