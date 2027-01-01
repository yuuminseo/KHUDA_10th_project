"""글의 유형과 저장해 둔 키워드를 로컬 LLM으로 고른다. 정해진 보기 안에서만 고르게 한다.

유형은 사전(document_types.json)에서 찾지 못했을 때만 묻는다. 지시문에 "보고서"라고 적혀 있으면 그대로 따른다.
원본 문서는 앞부분만 이 컴퓨터의 LLM에 보낸다. 로컬 모델이 아닌 것으로 바꿀 때 주의한다.
"""

from typing import Protocol

from ..contracts.memory import TemplateKeyword
from . import catalog, ollama

NONE = "없음"
# 사전에 없는 글이 비슷한 종류로 잘못 분류되지 않도록 보기에만 더한다. 고르면 "없음"과 같다.
_OTHERS = ("강의자료", "뉴스 기사", "설명서", "규칙과 법")
_HEAD = 600  # 유형은 앞부분만 읽어도 알 수 있다.


class Classifier(Protocol):
    """실패하면 ollama.LLMUnavailable을 낸다."""

    def document_type(self, instruction: str, document: str | None) -> str | None:
        """document_types.json에 있는 유형 하나. 맞는 것이 없으면 None."""
        ...

    def keyword(self, instruction: str, keywords: list[TemplateKeyword]) -> str | None:
        """요청에 맞는 키워드 하나. 맞는 것이 없으면 None."""
        ...


class OllamaClassifier:
    def __init__(
        self, model: str = ollama.DEFAULT_MODEL, url: str = ollama.URL, timeout: float = 120
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout

    def document_type(self, instruction: str, document: str | None) -> str | None:
        kinds = [*catalog.document_types(), *_OTHERS]
        head = document[:_HEAD] if document else NONE
        # 보기는 답의 형식(enum)에만 넣으면 모델이 읽지 못하므로 글로도 적는다.
        text = f"[보기]\n{', '.join([*kinds, NONE])}\n\n[지시문]\n{instruction}\n\n[원본 문서의 앞부분]\n{head}"
        kind = self._pick(catalog.guide("document_type"), text, kinds)
        return None if kind in _OTHERS else kind

    def keyword(self, instruction: str, keywords: list[TemplateKeyword]) -> str | None:
        rows = [f"- {k.keyword} (전에 한 요청: {' / '.join(k.instructions)})" for k in keywords]
        text = "\n".join(["[저장된 키워드]", *rows, "", "[새 요청]", instruction])
        return self._pick(catalog.guide("keyword"), text, [k.keyword for k in keywords])

    def _pick(self, guide: str, text: str, options: list[str]) -> str | None:
        choices = {"선택": [*options, NONE]}
        answer = ollama.select(self._url, self._model, guide, text, choices, timeout=self._timeout)["선택"]
        return None if answer == NONE else answer
