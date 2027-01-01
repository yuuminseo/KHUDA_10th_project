"""LLM 판단기. 규칙이 값을 찾지 못한 조건만 로컬 LLM에 물어 ASK, CONFIRM, INFER 가운데 하나로 나눈다.

- CONFIRM: 지시문에 답이 드러나 있다 -> 그 값을 쓴다.
- INFER: 지시문으로 짐작할 수 있다 -> 새 글의 분위기나 분량이면 그 값을 쓰고,
  모호한 표현의 뜻이나 수정 범위처럼 잘못 짐작하면 안 되는 조건이면 질문의 첫 번째 선택지로 보여준다.
- ASK: 알 수 없다 -> 질문한다.

LLM은 정해진 선택지 안에서만 고르며, 날짜나 장소 같은 내용은 묻지 않는다. 원본 문서는 보내지 않는다.
"""

import logging

from ...contracts.pipeline import (
    Action,
    Evidence,
    EvidenceSource,
    IntentInput,
    IntentPrediction,
    SlotPrediction,
    expression_slot,
)
from .. import catalog, ollama
from ..catalog import Impact
from . import IntentJudge
from .rules import GUESSED, UNSURE, RuleJudge

_log = logging.getLogger(__name__)


class OllamaIntentJudge:
    def __init__(
        self,
        model: str = ollama.DEFAULT_MODEL,
        url: str = ollama.URL,
        timeout: float = 120,
        rules: IntentJudge | None = None,
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout
        self._rules = rules or RuleJudge()

    def predict(self, intent_input: IntentInput) -> IntentPrediction:
        prediction = self._rules.predict(intent_input)
        unknown = {s.slot for s in prediction.slots if s.value is None}
        questions = {
            slot: question
            for slot, question in _questions(prediction.task_type, intent_input).items()
            if slot in unknown
        }
        if not questions:
            return prediction
        numbered = {str(n): slot for n, slot in enumerate(questions, 1)}
        try:
            answers = ollama.select(
                self._url,
                self._model,
                catalog.guide("intent"),
                _ask(intent_input, [questions[slot] for slot in numbered.values()]),
                {n: _choices(questions[slot][1]) for n, slot in numbered.items()},
                timeout=self._timeout,
            )
        except ollama.LLMUnavailable as error:
            _log.warning("LLM 판단을 쓰지 못해 규칙으로 판단합니다: %s", error)
            return prediction
        found = {}
        for number, slot in numbered.items():
            action, _, index = answers[number].partition(" ")
            if action != Action.ASK.name:
                value = questions[slot][1][int(index) - 1]
                found[slot] = _predict(slot, value, action, prediction.task_type)
        slots = tuple(found.get(s.slot, s) for s in prediction.slots)
        return prediction.model_copy(update={"slots": slots})


def _questions(task_type: str, intent_input: IntentInput) -> dict[str, tuple[str, tuple[str, ...]]]:
    """선택지가 있어 LLM이 고를 수 있는 조건 -> (질문, 선택지)"""
    if task_type == catalog.IMAGE:
        return {}
    found = {}
    for expression in intent_input.expressions:
        if spec := catalog.ambiguous_expressions().get(expression):
            options = tuple(o for o in spec.meanings if intent_input.has_document or "원문" not in o)
            found[expression_slot(expression)] = (f'"{expression}"의 뜻은?', options)
    plan = catalog.interview()
    kind = plan.kind(intent_input.document_type)
    for spec in catalog.tasks()[task_type].slots:
        if task_type == catalog.WRITING:
            if spec.name in intent_input.askable:
                question = plan.question(spec.name, kind)
                found[spec.name] = (question.text, question.options)
        elif spec.impact is Impact.HIGH:
            found[spec.name] = (spec.question, spec.options)
    return {slot: question for slot, question in found.items() if question[1]}


def _ask(intent_input: IntentInput, questions: list[tuple[str, tuple[str, ...]]]) -> str:
    rows = [f"[지시문]\n{intent_input.instruction}"]
    if intent_input.document_type:
        rows.append(f"[글 종류]\n{intent_input.document_type}")
    for number, (text, options) in enumerate(questions, 1):
        listed = " ".join(f"({n}) {option}" for n, option in enumerate(options, 1))
        rows.append(f"[질문 {number}]\n{text}\n{listed}")
    return "\n\n".join(rows)


def _choices(options: tuple[str, ...]) -> list[str]:
    numbers = range(1, len(options) + 1)
    actions = (Action.CONFIRM.name, Action.INFER.name)
    return [Action.ASK.name, *(f"{action} {n}" for action in actions for n in numbers)]


def _predict(slot: str, value: str, action: str, task_type: str) -> SlotPrediction:
    taste = task_type == catalog.WRITING and not slot.startswith(expression_slot(""))
    return SlotPrediction(
        slot=slot,
        value=value,
        confidence=GUESSED if action == Action.CONFIRM.name or taste else UNSURE,
        evidence=(Evidence(source=EvidenceSource.LLM, text="지시문을 읽고 고른 값"),),
    )
