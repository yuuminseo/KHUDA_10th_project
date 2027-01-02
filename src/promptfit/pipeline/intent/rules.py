"""규칙 기반 판단기. 학습 모델이 없거나 품질 기준에 미달할 때 사용한다."""

from ...contracts.memory import RetrievedMemory
from ...contracts.pipeline import (
    Evidence,
    EvidenceSource,
    IntentInput,
    IntentPrediction,
    SlotPrediction,
    expression_slot,
)
from .. import catalog
from ..analysis import FOLLOWUP, find_task
from ..catalog import SlotSpec

EXPLICIT = 1.0
CHOSEN = 0.95  # 사용자가 고른 템플릿의 값
GUESSED = 0.7  # 원본 글의 말투로 짐작한 값
UNSURE = 0.5  # 사용자가 확인하지 않았거나 서로 충돌하는 메모리


class RuleJudge:
    def predict(self, intent_input: IntentInput) -> IntentPrediction:
        if intent_input.template:
            # 템플릿에서 정한 뜻은 이번 요청에 그 말이 없어도 조건으로 쓴다.
            prefix = expression_slot("")
            saved = [s.removeprefix(prefix) for s in intent_input.template.conditions if s.startswith(prefix)]
            merged = tuple(dict.fromkeys([*intent_input.expressions, *saved]))
            intent_input = intent_input.model_copy(update={"expressions": merged})
        if intent_input.task_type:
            task_type, confidence = intent_input.task_type, intent_input.task_confidence
        else:
            task_type, confidence = find_task(intent_input.instruction)
        return IntentPrediction(
            task_type=task_type,
            task_confidence=confidence,
            slots=(
                *(_expression_meaning(e, intent_input) for e in intent_input.expressions),
                *(_slot_value(spec, intent_input) for spec in catalog.tasks()[task_type].slots),
            ),
        )


def _expression_meaning(expression: str, intent_input: IntentInput) -> SlotPrediction:
    memories = [m for m in intent_input.relevant_memory if m.item.expression == expression]
    slot = expression_slot(expression)
    return _from_template(slot, intent_input) or _from_memory(slot, memories) or _unknown(slot)


def _reuse(
    slot: str,
    memories: list[RetrievedMemory],
    intent_input: IntentInput,
    per_document: bool = False,
) -> SlotPrediction | None:
    """글마다 다시 정할 조건(per_document)은 이어 고치는 요청이 아니면 후보로만 보여준다."""
    prediction = _from_memory(slot, memories)
    if prediction is None or FOLLOWUP.search(intent_input.instruction) or not per_document:
        return prediction
    return prediction.model_copy(update={"confidence": min(prediction.confidence, UNSURE)})


def _slot_value(spec: SlotSpec, intent_input: IntentInput) -> SlotPrediction:
    slot = spec.name
    # 현재 요청에서 명시한 조건이 메모리보다 항상 우선한다.
    if value := intent_input.explicit_slots.get(slot):
        return _predict(slot, value, EXPLICIT, Evidence(source=EvidenceSource.REQUEST, text=value))
    if prediction := _from_template(slot, intent_input):
        return prediction
    memories = [
        m for m in intent_input.relevant_memory if m.item.slot == slot and not m.item.expression
    ]
    if slot == catalog.DETAILS and not FOLLOWUP.search(intent_input.instruction):
        memories = []  # 같은 대화라도 다른 글에 앞 글의 내용을 넣지 않는다.
    per_document = spec.document_question is not None  # 글마다 다시 정할 조건
    if prediction := _reuse(slot, memories, intent_input, per_document):
        return prediction
    if slot == "말투" and spec.from_document and (tone := intent_input.document_tone):
        return _predict(slot, tone, GUESSED, Evidence(source=EvidenceSource.DOCUMENT, text=tone))
    return _unknown(slot)


def _from_template(slot: str, intent_input: IntentInput) -> SlotPrediction | None:
    template = intent_input.template
    if template is None or not (value := template.conditions.get(slot)):
        return None
    evidence = Evidence(
        source=EvidenceSource.MEMORY, text=f"{template.keyword} 템플릿", memory_id=template.id
    )
    return _predict(slot, value, CHOSEN, evidence)


def _from_memory(slot: str, memories: list[RetrievedMemory]) -> SlotPrediction | None:
    if not memories:
        return None
    # 확인된 메모리를 먼저 보고, 그 안에서는 메모리 파트가 정한 관련도 순서를 따른다.
    best = max(memories, key=lambda m: (m.item.user_confirmed, m.relevance))
    conflict = any(
        m.item.value != best.item.value
        and m.item.user_confirmed
        and m.relevance >= best.relevance
        for m in memories
    )
    confidence = best.relevance
    if conflict or not best.item.user_confirmed:
        confidence = min(confidence, UNSURE)
    evidence = Evidence(
        source=EvidenceSource.MEMORY, text=best.item.source_text, memory_id=best.item.id
    )
    return _predict(slot, best.item.value, confidence, evidence)


def _predict(slot: str, value: str, confidence: float, evidence: Evidence) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=value, confidence=confidence, evidence=(evidence,))


def _unknown(slot: str) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=None, confidence=0)
