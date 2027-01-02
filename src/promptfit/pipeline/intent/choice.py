"""규칙이 확신하지 못한 것만 로컬 LLM에 물어, 정해진 목록에서 고르게 한다.

지시문에 단서가 없으면 부르지 않는다. 작은 모델은 단서가 없어도 짐작해서 고르기 때문이다.
고른 값은 확정하지 않고 추론으로만 쓰며, 메모리에 저장하지 않는다. 원본 문서는 보내지 않는다.
"""

import json
from typing import Protocol

from ...contracts.pipeline import Evidence, EvidenceSource, IntentPrediction, SlotPrediction
from .. import catalog, ollama
from ..analysis import Analysis, leftover

TASK = "작업"
SCOPE = "수정 범위"
PICKED = 0.7  # 추론에는 쓰지만 확정하지 않는 신뢰도. 모델이 계산한 확률이 아니다.
SUGGESTED = 0.5  # 쓰지 않고 질문의 첫 번째 선택지로만 보여준다.
_UNSURE = "모름"


class ChooserUnavailable(Exception):
    """LLM에 연결하지 못했거나 답을 읽을 수 없다."""


class Chooser(Protocol):
    def choose(self, name: str, options: tuple[str, ...], instruction: str) -> str | None:
        """options에서 하나를 고른다. 알 수 없으면 None, 실패하면 ChooserUnavailable을 낸다."""
        ...


class OllamaChooser:
    def __init__(
        self, model: str = ollama.DEFAULT_MODEL, url: str = ollama.URL, timeout: float = 120
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout

    def choose(self, name: str, options: tuple[str, ...], instruction: str) -> str | None:
        schema = {
            "type": "object",
            "properties": {name: {"type": "string", "enum": [*options, _UNSURE]}},
            "required": [name],
        }
        try:
            content = ollama.chat(
                self._url,
                self._model,
                catalog.choice_guide(name),
                f"지시문: {instruction}",
                limit=30,
                timeout=self._timeout,
                format=schema,
            )
            value = json.loads(content)[name]
            if value not in (*options, _UNSURE):
                raise ValueError("목록에 없는 답입니다")
        except ollama.ERRORS as error:
            raise ChooserUnavailable(str(error)) from error
        return None if value == _UNSURE else value


def pick_task(
    chooser: Chooser, instruction: str, guess: tuple[str, float]
) -> tuple[str, float]:
    """규칙이 짐작한 작업(guess)이 확실하지 않으면 다시 고른다. 알 수 없으면 짐작한 대로 둔다."""
    task_type, confidence = guess
    if confidence == 1 or task_type not in catalog.EDITING or not leftover(instruction, task_type, ()):
        return guess
    picked = chooser.choose(TASK, catalog.EDITING, instruction)
    return (picked, PICKED) if picked else guess


def fill_scope(
    chooser: Chooser, instruction: str, analysis: Analysis, prediction: IntentPrediction
) -> IntentPrediction:
    """어디까지 고칠지 규칙이 못 찾았지만 지시문에 적혀 있을 수 있을 때 고른다."""
    if prediction.task_confidence < 1:
        return prediction  # 작업도 짐작한 것이면 범위까지 짐작하지 않고 묻는다.
    slot = next((s for s in prediction.slots if s.slot == SCOPE), None)
    # 모호한 표현은 뜻을 따로 물으므로 범위를 알려 주는 단서로 보지 않는다.
    if slot is None or slot.value or not leftover(instruction, prediction.task_type, analysis.expressions):
        return prediction
    spec = next(s for s in catalog.tasks()[prediction.task_type].slots if s.name == SCOPE)
    picked = chooser.choose(SCOPE, spec.options, instruction)
    if picked is None:
        return prediction
    # "맞춤법만"은 다른 질문과 수정을 모두 막으므로, 잘못 고르지 않게 사용자에게 확인한다.
    confidence = SUGGESTED if picked in spec.final_options else PICKED
    evidence = Evidence(source=EvidenceSource.MODEL, text=instruction)
    filled = SlotPrediction(slot=SCOPE, value=picked, confidence=confidence, evidence=(evidence,))
    slots = tuple(filled if s.slot == SCOPE else s for s in prediction.slots)
    return prediction.model_copy(update={"slots": slots})
