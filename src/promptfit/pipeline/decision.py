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
from . import catalog, image
from .catalog import Impact, QuestionSpec, SlotSpec

CONFIRM_FROM = 0.9  # 이 이상이고 요청이나 원본 글에 근거가 있으면 확정
INFER_FROM = 0.6  # 이 이상이면 추론한 값을 사용
MAX_QUESTIONS = 7
_STYLE = (catalog.MOOD, catalog.LENGTH, *image.LOOK)  # 내용을 먼저 묻고 마지막에 묻는 조건


@dataclass(frozen=True)
class DecisionResult:
    decisions: tuple[SlotDecision, ...]
    unresolved_slots: tuple[str, ...]
    questions: tuple[Question, ...]


def decide(
    prediction: IntentPrediction,
    document_type: str | None,
    expressions: tuple[str, ...],
    interview: dict[str, QuestionSpec],
    has_document: bool,
    quotes: dict[str, str] | None = None,
    infer_only: bool = False,
) -> DecisionResult:
    """값을 쓸 조건과 물을 조건을 나눈다. 질문은 묻는 순서대로 담는다.

    infer_only는 사용자가 템플릿을 골랐을 때 쓴다. 묻지 않고 추론하며, 추론할 수 없는 내용은 빈칸으로 둔다.
    """
    is_known = _is_usable if infer_only else _is_sure
    specs = {spec.name: spec for spec in catalog.tasks()[prediction.task_type].slots}
    unknown = {slot.slot: slot for slot in prediction.slots if not is_known(slot)}
    vague = [slot for e in expressions if (slot := expression_slot(e)) in unknown]
    drawing = prediction.task_type == catalog.IMAGE
    if infer_only:
        asked = []
    elif drawing:
        asked = _in_order([s for s in interview if s in unknown], vague)
    elif prediction.task_type == catalog.WRITING:
        asked = _interview_order([s for s in interview if s in unknown], vague, interview)
    else:
        high = [s for s in unknown if s in specs and specs[s].impact is Impact.HIGH]
        if vague and prediction.task_type == catalog.TONE:
            high = []  # "어른스럽게 바꿔 줘"의 뜻이 곧 말투다.
        # "맞춤법만"이면 글의 내용이나 모양을 물을 필요가 없다.
        finished = any(
            s.value in specs[s.slot].final_options
            for s in prediction.slots
            if s.slot in specs and is_known(s)
        )
        chosen = [] if finished else [s for s in interview if s in unknown]
        asked = [*high, *vague, *chosen][:MAX_QUESTIONS]

    decisions: list[SlotDecision] = []
    unresolved: list[str] = []
    for slot in prediction.slots:
        if is_known(slot):
            decisions.append(_accept(slot))
        elif slot.slot in asked:
            decisions.append(
                SlotDecision(
                    slot=slot.slot,
                    action=Action.ASK,
                    confidence=slot.confidence,
                    reason="근거 부족, 오판 영향 높음",
                )
            )
        elif default := default_decision(slot.slot, prediction.task_type, document_type):
            decisions.append(default)
        elif (
            slot.slot in vague
            or (slot.slot in specs and specs[slot.slot].required)
            or (infer_only and slot.slot in interview and interview[slot.slot].required)
        ):
            unresolved.append(slot.slot)

    expression_of = {expression_slot(e): e for e in expressions}
    questions = tuple(
        _question(unknown[s], expression_of.get(s), interview.get(s), specs.get(s), has_document, drawing)
        for s in asked
    )
    questions = tuple(
        q.model_copy(update={"quote": (quotes or {}).get(q.slot)}) for q in _no_repeat(questions, specs)
    )
    return DecisionResult(tuple(decisions), tuple(unresolved), questions)


def _no_repeat(questions: tuple[Question, ...], specs: dict[str, SlotSpec]) -> list[Question]:
    """따로 물을 것은 모호한 표현의 선택지에서 뺀다. 예: 표로 정리할지 물으면 "깔끔하게"의 뜻에서 뺀다."""
    replaced = {
        option
        for q in questions
        if (spec := specs.get(q.slot)) and spec.document_question
        for option in spec.document_question.replaces
    }
    return [
        q.model_copy(update={"options": tuple(o for o in q.options if o not in replaced)})
        if q.expression
        else q
        for q in questions
    ]


def _interview_order(
    slots: list[str], vague: list[str], interview: dict[str, QuestionSpec]
) -> list[str]:
    """내용, 모호한 표현, 분위기와 분량의 순서. 꼭 물을 것이 없으면 아무것도 묻지 않는다."""
    if not vague and not any(interview[slot].required for slot in slots):
        return []
    return _in_order(slots, vague)


def _in_order(slots: list[str], vague: list[str]) -> list[str]:
    style = [slot for slot in slots if slot in _STYLE]
    facts = [slot for slot in slots if slot not in _STYLE]
    room = max(MAX_QUESTIONS - len(vague) - len(style), 0)
    return [*facts[:room], *vague, *style][:MAX_QUESTIONS]


def default_decision(slot: str, task_type: str, document_type: str | None) -> SlotDecision | None:
    spec = next((s for s in catalog.tasks()[task_type].slots if s.name == slot), None)
    if spec is None or not (default := spec.default_for(document_type)):
        return None
    return SlotDecision(
        slot=slot,
        action=Action.INFER,
        value=default,
        confidence=0,
        evidence=(Evidence(source=EvidenceSource.DEFAULT),),
        reason="안전한 기본값",
    )


def drop_conflicts(
    decisions: tuple[SlotDecision, ...], task_type: str, instruction: str
) -> tuple[SlotDecision, ...]:
    """기본값이나 원본 글로 추정한 값 가운데 사용자가 원한 것과 어긋나는 값을 뺀다.

    instruction은 모호한 표현을 정한 뜻으로 고친 지시문이다.
    예: 군더더기를 덜어 달라고 했으면 "분량은 원문과 비슷하게"를 쓰지 않는다.
    """
    patterns = {spec.name: spec.guess_unless for spec in catalog.tasks()[task_type].slots}
    chosen = [d.value for d in decisions if d.value and not is_guess(d)]
    wanted = " ".join([instruction, *chosen])
    return tuple(
        d
        for d in decisions
        if not (is_guess(d) and (p := patterns.get(d.slot)) and p.search(wanted))
    )


def is_guess(decision: SlotDecision) -> bool:
    guesses = {EvidenceSource.DEFAULT, EvidenceSource.DOCUMENT}
    return bool(decision.evidence) and all(e.source in guesses for e in decision.evidence)


def _is_sure(slot: SlotPrediction) -> bool:
    return slot.value is not None and slot.confidence >= INFER_FROM


def _is_usable(slot: SlotPrediction) -> bool:
    """묻지 않을 때는 LLM이 확신하지 못한 값도 쓴다. 앞 글에서 온 날짜 같은 값은 여전히 쓰지 않는다."""
    return _is_sure(slot) or (
        slot.value is not None and any(e.source is EvidenceSource.LLM for e in slot.evidence)
    )


def _accept(slot: SlotPrediction) -> SlotDecision:
    grounded = any(e.source in CONFIRMABLE for e in slot.evidence)
    return SlotDecision(
        slot=slot.slot,
        action=Action.CONFIRM if grounded and slot.confidence >= CONFIRM_FROM else Action.INFER,
        value=slot.value,
        confidence=slot.confidence,
        evidence=slot.evidence,
    )


def _question(
    slot: SlotPrediction,
    expression: str | None,
    interview: QuestionSpec | None,
    spec: SlotSpec | None,
    has_document: bool,
    drawing: bool = False,
) -> Question:
    example, multiline = None, False
    if expression is not None:
        known = catalog.ambiguous_expressions(drawing).get(expression)
        options = known.meanings if known else image.HOW_TO_SHOW if drawing else ()
        if not has_document:
            options = tuple(o for o in options if "원문" not in o)
        text = f'"{expression}"의 뜻을 {"골라" if options else "구체적으로 적어"} 주세요.'
    elif interview is not None:
        text, options = interview.text, interview.options
        example, multiline = interview.example, interview.multiline
    elif spec is not None and spec.question is not None:
        text, options = spec.question, spec.options
    else:
        raise ValueError(f"조건 목록에 없는 슬롯입니다: {slot.slot}")
    # 확실하지 않은 메모리 값은 확정하지 않고 첫 번째 후보로만 보여준다.
    if slot.value is not None and (options or interview is not None):
        options = (slot.value, *(o for o in options if o != slot.value))
    return Question(
        slot=slot.slot,
        text=text,
        options=options,
        example=example,
        multiline=multiline,
        expression=expression,
        final_options=spec.final_options if spec is not None else (),
    )
