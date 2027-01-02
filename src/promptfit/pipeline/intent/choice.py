"""규칙이 확신하지 못한 작업 유형만 로컬 LLM에 물어, 정해진 목록에서 고르게 한다.

지시문에 단서가 없으면 부르지 않는다. 작은 모델은 단서가 없어도 짐작해서 고르기 때문이다.
고른 작업은 확정하지 않고 화면에서 바꿀 수 있게 한다. 원본 문서는 보내지 않는다.
"""

from typing import Protocol

from .. import catalog, ollama
from ..analysis import leftover

PICKED = 0.7  # 추론에는 쓰지만 확정하지 않는 신뢰도. 모델이 계산한 확률이 아니다.
_TASK = "작업"
_UNSURE = "모름"


class Chooser(Protocol):
    def task(self, instruction: str) -> str | None:
        """catalog.EDITING에서 하나를 고른다. 알 수 없으면 None, 실패하면 ollama.LLMUnavailable을 낸다."""
        ...


class OllamaChooser:
    def __init__(
        self, model: str = ollama.DEFAULT_MODEL, url: str = ollama.URL, timeout: float = 120
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout

    def task(self, instruction: str) -> str | None:
        choices = {_TASK: [*catalog.EDITING, _UNSURE]}
        text = f"지시문: {instruction}"
        answer = ollama.select(
            self._url, self._model, catalog.guide("task"), text, choices, timeout=self._timeout
        )[_TASK]
        return None if answer == _UNSURE else answer


def pick_task(
    chooser: Chooser, instruction: str, guess: tuple[str, float]
) -> tuple[str, float]:
    """규칙이 짐작한 작업(guess)이 확실하지 않으면 다시 고른다. 알 수 없으면 짐작한 대로 둔다."""
    task_type, confidence = guess
    if confidence == 1 or task_type not in catalog.EDITING or not leftover(instruction, task_type, ()):
        return guess
    picked = chooser.task(instruction)
    return (picked, PICKED) if picked else guess
