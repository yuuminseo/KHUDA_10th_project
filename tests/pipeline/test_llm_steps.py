"""글 종류 분류에서 LLM의 답을 어디까지 믿는지 확인한다. 실제 모델의 품질은 확인하지 않는다."""

import json
import re
import time

import pytest

from promptfit.contracts.memory import TemplateKeyword
from promptfit.pipeline import catalog, ollama
from promptfit.pipeline.analysis import find_document_type
from promptfit.pipeline.classify import _OTHERS, OllamaClassifier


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
