"""LLM 판단기. 규칙으로 정하지 못한 조건 가운데 추론해도 되는 것만 로컬 LLM에 묻는다.

- CONFIRM: 지시문에 적힌 값. 규칙(rules.py)이 찾는다.
- INFER: 새 글의 읽는 사람, 분위기, 분량은 LLM이 지시문을 보고 고른다.
- ASK: LLM이 알 수 없다고 한 조건과, 처음부터 LLM에 묻지 않는 조건.

모호한 표현의 뜻과 수정 범위는 LLM에 묻지 않는다. qwen3 4B로 재 보니 "표로 만들어 주면 좋겠어"라고
적어도 "깔끔하게"를 "군더더기 없이"로 골랐다. 더 큰 모델로 바꾸면 _questions에 더해 다시 재 본다.
날짜나 장소 같은 내용도 묻지 않으며, 원본 문서는 보내지 않는다.
"""

import logging
import re

from ...contracts.pipeline import (
    Evidence,
    EvidenceSource,
    IntentInput,
    IntentPrediction,
    SlotPrediction,
)
from .. import catalog, ollama
from . import IntentJudge
from .rules import GUESSED, RuleJudge

ASK = "ASK"
# 이런 말이 없으면 모델이 근거 없이 길이를 정하므로 분량은 사용자에게 묻는다.
_LENGTH_HINT = re.compile(r"짧|길게|길이|간단|간략|간결|자세|상세|한\s?줄|몇\s?줄")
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
        questions = _questions(prediction.task_type, intent_input, unknown)
        if not questions:
            return prediction
        numbered = {str(n): slot for n, slot in enumerate(questions, 1)}
        try:
            answers = ollama.select(
                self._url,
                self._model,
                catalog.guide("intent"),
                _ask(intent_input, list(questions.values())),
                {n: [ASK, *questions[slot].options] for n, slot in numbered.items()},
                timeout=self._timeout,
            )
        except ollama.LLMUnavailable as error:
            _log.warning("LLM 판단을 쓰지 못해 규칙으로 판단합니다: %s", error)
            return prediction
        found = {slot: answers[n] for n, slot in numbered.items() if answers[n] != ASK}
        evidence = (Evidence(source=EvidenceSource.LLM, text="지시문을 읽고 고른 값"),)
        slots = tuple(
            SlotPrediction(slot=s.slot, value=found[s.slot], confidence=GUESSED, evidence=evidence)
            if s.slot in found
            else s
            for s in prediction.slots
        )
        return prediction.model_copy(update={"slots": slots})


def _questions(
    task_type: str, intent_input: IntentInput, unknown: set[str]
) -> dict[str, catalog.QuestionSpec]:
    """LLM에 물을 조건. 새 글을 쓸 때 묻는 것 가운데 선택지가 있고 지침으로 쓰이는 것만 고른다."""
    if task_type != catalog.WRITING:
        return {}
    plan = catalog.interview()
    kind = plan.kind(intent_input.document_type)
    names = catalog.tasks()[task_type].slot_names
    asked = [slot for slot in intent_input.askable if slot in unknown and slot in names]
    if not _LENGTH_HINT.search(intent_input.instruction):
        asked = [slot for slot in asked if slot != catalog.LENGTH]
    questions = {slot: plan.question(slot, kind) for slot in asked}
    return {slot: question for slot, question in questions.items() if question.options}


def _ask(intent_input: IntentInput, questions: list[catalog.QuestionSpec]) -> str:
    rows = [f"[지시문]\n{intent_input.instruction}"]
    if intent_input.document_type:
        rows.append(f"[글 종류]\n{intent_input.document_type}")
    for number, question in enumerate(questions, 1):
        rows.append(f"[질문 {number}]\n{question.text}\n{' / '.join(question.options)}")
    return "\n\n".join(rows)
