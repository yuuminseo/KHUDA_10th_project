"""LLM의 한 글자 답을 판정으로 바꾸고, 읽을 수 없으면 오류로 알리는지 확인한다."""

import pytest

from promptfit.pipeline import ollama
from promptfit.pipeline.judge import JudgeUnavailable, OllamaJudge


@pytest.mark.parametrize(("answer", "supported"), [("O", True), ("X", False), (" x", False)])
def test_letter_becomes_judgement(monkeypatch, answer, supported):
    seen = []
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: seen.append(args) or answer)
    assert OllamaJudge().supports("비가 온다.", "비가 옵니다.") is supported
    assert "비가 온다." in seen[0][-1] and "비가 옵니다." in seen[0][-1]


def test_unreadable_answer_is_not_a_judgement(monkeypatch):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: "글")
    with pytest.raises(JudgeUnavailable):
        OllamaJudge().supports("비가 온다.", "비가 옵니다.")


def test_unreachable_model():
    with pytest.raises(JudgeUnavailable):
        OllamaJudge(url="http://127.0.0.1:9", timeout=2).supports("비가 온다.", "비가 옵니다.")
