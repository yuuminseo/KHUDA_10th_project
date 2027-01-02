"""답변 검사의 2차 처리. 답변 문장이 원본 문서에 근거하는지 로컬 LLM에 한 문장씩 묻는다.

작은 모델이라 틀릴 수 있으므로 결과는 "확인해 볼 곳"으로만 보여준다.
이 단계에서는 원본 문서를 LLM에 보낸다. 로컬 모델이 아닌 것으로 바꿀 때 주의한다.
"""

from typing import Protocol

from . import catalog, ollama
from .answer_check import excerpt


class JudgeUnavailable(Exception):
    """LLM에 연결하지 못했거나 답을 읽을 수 없다."""


class SentenceJudge(Protocol):
    def supports(self, document: str, sentence: str) -> bool:
        """문장의 내용이 원본에 있으면 True. 실패하면 JudgeUnavailable을 낸다."""
        ...


class OllamaJudge:
    def __init__(
        self, model: str = ollama.DEFAULT_MODEL, url: str = ollama.URL, timeout: float = 120
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout

    def supports(self, document: str, sentence: str) -> bool:
        # 이유까지 쓰게 하면 문장마다 몇 초씩 더 걸려서 한 글자로만 답하게 한다.
        question = (
            f"[원문]\n{excerpt(document, sentence)}\n\n[문장]\n{sentence}\n\n"
            "문장의 내용이 모두 원문에 적혀 있으면 O, 하나라도 원문에 적혀 있지 않거나 뜻이 달라졌으면 X로만 답한다."
        )
        try:
            answer = ollama.chat(
                self._url, self._model, catalog.guide("judge"), question, limit=1, timeout=self._timeout
            ).strip()
            return {"O": True, "X": False}[answer.upper()]
        except ollama.ERRORS as error:
            raise JudgeUnavailable(str(error)) from error
