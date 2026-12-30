"""5단계. 정한 조건을 구체적인 지침 문장으로 바꾸고, 타겟 모델별 템플릿에 넣어 프롬프트를 조립한다."""

from collections.abc import Iterable
from string import Template

from ..contracts.pipeline import PromptRequest, SlotDecision
from . import catalog
from .expressions import revise

_EXPRESSION = "표현"


def assemble(
    request: PromptRequest,
    task_type: str,
    decisions: Iterable[SlotDecision],
    unresolved_slots: Iterable[str],
    document_type: str | None,
    added: Iterable[str] = (),
) -> str:
    task = catalog.tasks()[task_type]
    decisions = tuple(decisions)
    names = {"document_type": document_type or "글"}
    lines = [*directives(decisions, unresolved_slots).values(), *added]
    values = {
        "role": Template(task.role).substitute(names),
        "task": Template(task.instruction).substitute(names),
        "directives": "\n".join(f"- {line}" for line in lines),
        "principles": "\n".join(f"- {p}" for p in task.principles),
        "instruction": revised_instruction(request.instruction, decisions),
        "document": request.document or "",
    }
    # 값이 없는 변수가 있는 블록은 뺀다. 치환 전에 나누므로 원문 속 빈 줄은 영향을 주지 않는다.
    blocks = [Template(b) for b in catalog.template(request.target_model).strip().split("\n\n")]
    return "\n\n".join(
        b.substitute(values) for b in blocks if all(values[name] for name in b.get_identifiers())
    )


def revised_instruction(instruction: str, decisions: Iterable[SlotDecision]) -> str:
    """모호한 표현을 정한 뜻으로 고친 지시문."""
    return revise(instruction, known_meanings(decisions))


def known_meanings(decisions: Iterable[SlotDecision]) -> dict[str, str]:
    """모호한 표현 -> 정해진 뜻"""
    return {e: d.value for d in decisions if d.value and (e := _expression(d.slot))}


def directives(
    decisions: Iterable[SlotDecision], unresolved_slots: Iterable[str]
) -> dict[str, str]:
    """조건 이름 -> 지침 문장. 뜻을 모르는 표현도 포함한다."""
    known = {d.slot: directive(d.slot, d.value) for d in decisions if d.value}
    return known | {slot: directive(slot, None) for slot in unresolved_slots if _expression(slot)}


def directive(slot: str, value: str | None) -> str:
    """조건 하나를 AI가 따를 문장으로 바꾼다. value가 None이면 뜻을 아직 모르는 표현이다."""
    if expression := _expression(slot):
        sentences = catalog.directives()[_EXPRESSION]
        if value in sentences:
            return sentences[value]
        return Template(sentences["*" if value else "?"]).substitute(expression=expression, value=value)
    sentences = catalog.directives()[slot]
    return sentences.get(value) or Template(sentences["*"]).substitute(value=value)


def _expression(slot: str) -> str | None:
    kind, _, expression = slot.partition(":")
    return expression if kind == _EXPRESSION and expression else None
