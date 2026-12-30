"""4단계. 슬롯별 행동 결정: 신뢰도와 오판 영향도로 CONFIRM, INFER, ASK를 고른다."""

from dataclasses import dataclass

from ..contracts.pipeline import (
    CONFIRMABLE,
    Action,
    Evidence,
    EvidenceSource,
    IntentPrediction,
    Question,
    SlotDecision,
    SlotPrediction,
    expression_slot,
)
from . import catalog
from .catalog import Impact, SlotSpec

CONFIRM_FROM = 0.9  # 이 이상이고 요청이나 원본 글에 근거가 있으면 확정
INFER_FROM = 0.6  # 이 이상이면 추론한 값을 사용


@dataclass(frozen=True)
class DecisionResult:
    decisions: tuple[SlotDecision, ...]
    unresolved_slots: tuple[str, ...]
    question: Question | None


def decide(
    prediction: IntentPrediction,
    document_type: str | None,
    expressions: tuple[str, ...],
) -> DecisionResult:
    """질문은 최대 하나만 고른다. 모호한 표현의 뜻이 먼저이고, 그다음은 조건 목록의 순서를 따른다."""
    specs = {spec.name: spec for spec in catalog.tasks()[prediction.task_type].slots}
    expression_of = {expression_slot(e): e for e in expressions}
    decisions: list[SlotDecision] = []
    unresolved: list[str] = []
    question: Question | None = None

    askable = [
        slot.slot
        for slot in prediction.slots
        if not _is_known(slot)
        and (slot.slot not in specs or specs[slot.slot].impact is Impact.HIGH)
    ]
    askable.sort(key=lambda slot: slot not in expression_of)
    to_ask = askable[0] if askable else None

    for slot in prediction.slots:
        if _is_known(slot):
            decisions.append(_accept(slot))
            continue

        spec = specs.get(slot.slot)
        if slot.slot == to_ask:
            question = _question(slot, spec, expression_of.get(slot.slot))
            decisions.append(
                SlotDecision(
                    slot=slot.slot,
                    action=Action.ASK,
                    confidence=slot.confidence,
                    reason="근거 부족, 오판 영향 높음",
                )
            )
        elif spec is not None and (default := spec.default_for(document_type)):
            decisions.append(
                SlotDecision(
                    slot=slot.slot,
                    action=Action.INFER,
                    value=default,
                    confidence=slot.confidence,
                    evidence=(Evidence(source=EvidenceSource.DEFAULT),),
                    reason="안전한 기본값",
                )
            )
        elif spec is None or spec.required:
            unresolved.append(slot.slot)

    return DecisionResult(tuple(decisions), tuple(unresolved), question)


def drop_conflicts(
    decisions: tuple[SlotDecision, ...], task_type: str, instruction: str
) -> tuple[SlotDecision, ...]:
    """기본값이나 원본 글로 추정한 값 가운데 사용자가 원한 것과 어긋나는 값을 뺀다.

    instruction은 모호한 표현을 정한 뜻으로 고친 지시문이다.
    예: 군더더기를 덜어 달라고 했으면 "분량은 원문과 비슷하게"를 쓰지 않는다.
    """
    patterns = {spec.name: spec.guess_unless for spec in catalog.tasks()[task_type].slots}
    chosen = [d.value for d in decisions if d.value and not _is_guess(d)]
    wanted = " ".join([instruction, *chosen])
    return tuple(
        d
        for d in decisions
        if not (_is_guess(d) and (p := patterns.get(d.slot)) and p.search(wanted))
    )


def _is_guess(decision: SlotDecision) -> bool:
    guesses = {EvidenceSource.DEFAULT, EvidenceSource.DOCUMENT}
    return bool(decision.evidence) and all(e.source in guesses for e in decision.evidence)


def _is_known(slot: SlotPrediction) -> bool:
    return slot.value is not None and slot.confidence >= INFER_FROM


def _accept(slot: SlotPrediction) -> SlotDecision:
    grounded = any(e.source in CONFIRMABLE for e in slot.evidence)
    return SlotDecision(
        slot=slot.slot,
        action=Action.CONFIRM if grounded and slot.confidence >= CONFIRM_FROM else Action.INFER,
        value=slot.value,
        confidence=slot.confidence,
        evidence=slot.evidence,
    )


def _question(slot: SlotPrediction, spec: SlotSpec | None, expression: str | None) -> Question:
    if expression is not None:
        known = catalog.ambiguous_expressions().get(expression)
        options = known.meanings if known else ()
        text = f'"{expression}"의 뜻을 {"골라" if options else "구체적으로 적어"} 주세요.'
    elif spec is not None and spec.question is not None:
        text, options = spec.question, spec.options
    else:
        raise ValueError(f"조건 목록에 없는 슬롯입니다: {slot.slot}")
    # 확실하지 않은 메모리 값은 확정하지 않고 첫 번째 후보로만 보여준다.
    if slot.value is not None and options:
        options = (slot.value, *(o for o in options if o != slot.value))
    return Question(slot=slot.slot, text=text, options=options, expression=expression)
