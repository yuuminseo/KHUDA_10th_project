"""5단계. 정한 조건을 구체적인 지침 문장으로 바꾸고, 타겟 모델별 템플릿에 넣어 프롬프트를 조립한다."""

from collections.abc import Iterable
from string import Template

from ..contracts.pipeline import PromptMode, PromptRequest, SlotDecision
from . import catalog
from .expressions import revise
from .image import assemble_image, image_line
from .style import style_guide

_EXPRESSION = "표현"
_OUTPUT = "출력 형식"  # AI마다 권장하는 위치가 달라 다른 지침과 나눠 넣는다.


def assemble(
    request: PromptRequest,
    task_type: str,
    decisions: Iterable[SlotDecision],
    unresolved_slots: Iterable[str],
    document_type: str | None,
    added: Iterable[str] = (),
) -> str:
    task = catalog.tasks()[task_type]
    decisions, unresolved_slots = tuple(decisions), tuple(unresolved_slots)
    instruction = revised_instruction(request.instruction, decisions, task_type)
    if task_type == catalog.IMAGE:
        return assemble_image(request, decisions, unresolved_slots, document_type, instruction)
    names = {"document_type": document_type or "글"}
    facts = [directive(d.slot, d.value) for d in decisions if d.value and _is_fact(d.slot)]
    ruled = [d for d in decisions if not _is_fact(d.slot)]
    lines = directives(ruled, unresolved_slots)
    output = lines.pop(_OUTPUT, "")
    meanings = known_meanings(decisions)
    mode = PromptMode.GENERATE if task_type == catalog.WRITING else PromptMode.REVISE
    values = {
        "role": Template(task.role).substitute(names),
        "task": Template(task.instruction).substitute(names),
        "directives": _bullets(
            [
                *lines.values(),
                *_guidance(request, task_type, document_type),
                *_blanks(unresolved_slots),
                *added,
            ]
        ),
        "facts": _bullets(facts),
        "principles": _bullets(task.principles),
        "style": style_guide(task_type, document_type, decisions, request.instruction),
        "output": output,
        "examples": _examples(task, decisions),
        "definitions": _bullets(f'요청의 "{e}"는 "{m}"라는 뜻입니다.' for e, m in meanings.items()),
        "instruction": instruction,
        "document": request.document or "",
    }
    # 값이 없는 변수가 있는 블록은 뺀다. 치환 전에 나누므로 원문 속 빈 줄은 영향을 주지 않는다.
    blocks = [Template(b) for b in catalog.template(mode, request.target_model).strip().split("\n\n")]
    return "\n\n".join(
        b.substitute(values) for b in blocks if all(values[name] for name in b.get_identifiers())
    )


def _guidance(
    request: PromptRequest, task_type: str, document_type: str | None
) -> tuple[str, ...]:
    """글 종류와 상황에 맞는 지침."""
    if task_type != catalog.WRITING:
        return ()
    plan = catalog.interview()
    situation = plan.situation(request.instruction, document_type)
    return (*plan.kind(document_type).directives, *(situation.directives if situation else ()))


def _blanks(unresolved_slots: Iterable[str]) -> list[str]:
    """사용자가 건너뛴 질문. AI가 그럴듯하게 지어내지 않도록 이름을 들어 알린다."""
    slots = [s for s in unresolved_slots if _is_fact(s) or s == catalog.DETAILS]
    if not slots:
        return []
    names = ", ".join(f"[{slot}]" for slot in slots)
    return [f"사용자가 아직 알려 주지 않은 내용은 지어내지 말고 대괄호 빈칸으로 둡니다: {names}"]


def _is_fact(slot: str) -> bool:
    """지침 문장이 따로 없는 조건. 날짜나 장소처럼 글에 그대로 들어갈 내용이다."""
    return _expression(slot) is None and slot not in catalog.directives()


def _bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _examples(task: catalog.TaskSpec, decisions: Iterable[SlotDecision]) -> str:
    """정해진 조건에 맞는 예시만 고른다. 맞는 예시가 없으면 빈 문자열."""
    chosen = {(d.slot, d.value) for d in decisions}
    return "\n".join(
        f"<example>\n<input>{e.source}</input>\n<output>{e.result}</output>\n</example>"
        for e in task.examples
        if (e.slot, e.value) in chosen
    )


def revised_instruction(
    instruction: str, decisions: Iterable[SlotDecision], task_type: str | None = None
) -> str:
    """모호한 표현을 정한 뜻으로 고친 지시문."""
    return revise(instruction, known_meanings(decisions), image=task_type == catalog.IMAGE)


def known_meanings(decisions: Iterable[SlotDecision]) -> dict[str, str]:
    """모호한 표현 -> 정해진 뜻"""
    return {e: d.value for d in decisions if d.value and (e := _expression(d.slot))}


def directives(
    decisions: Iterable[SlotDecision], unresolved_slots: Iterable[str]
) -> dict[str, str]:
    """조건 이름 -> 지침 문장. 뜻을 모르는 표현도 포함한다."""
    known = {d.slot: directive(d.slot, d.value) for d in decisions if d.value}
    return known | {slot: directive(slot, None) for slot in unresolved_slots if _expression(slot)}


def prompt_line(slot: str, value: str, task_type: str) -> str:
    """정한 조건이 프롬프트에 들어간 모습. 빠진 조건이 없는지 검사할 때 쓴다."""
    return image_line(slot, value) if task_type == catalog.IMAGE else directive(slot, value)


def directive(slot: str, value: str | None) -> str:
    """조건 하나를 AI가 따를 문장으로 바꾼다. value가 None이면 뜻을 아직 모르는 표현이다."""
    if expression := _expression(slot):
        sentences = catalog.directives()[_EXPRESSION]
        if value in sentences:
            return sentences[value]
        return Template(sentences["*" if value else "?"]).substitute(expression=expression, value=value)
    if _is_fact(slot):
        return f"{slot}: {value}"
    sentences = catalog.directives()[slot]
    return sentences.get(value) or Template(sentences["*"]).substitute(value=value)


def _expression(slot: str) -> str | None:
    kind, _, expression = slot.partition(":")
    return expression if kind == _EXPRESSION and expression else None
