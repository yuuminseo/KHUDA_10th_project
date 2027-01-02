"""5단계. 정한 조건을 구체적인 지침 문장으로 바꾸고, 타겟 모델별 템플릿에 넣어 프롬프트를 조립한다."""

import re
from collections.abc import Iterable
from string import Template

from ..contracts.pipeline import PromptRequest, SlotDecision
from . import catalog
from .expressions import find_expressions, revise
from .style import style_guide

_EXPRESSION = "표현"
_REFERENCE = 2000  # 예시로 넣을 결과문의 최대 길이
_OUTPUT = "출력 형식"  # AI마다 권장하는 위치가 달라 다른 지침과 나눠 넣는다.


def assemble(
    request: PromptRequest,
    task_type: str,
    decisions: Iterable[SlotDecision],
    unresolved_slots: Iterable[str],
    document_type: str | None,
    added: Iterable[str] = (),
    reference: str | None = None,
) -> str:
    """reference는 사용자가 고른 템플릿의 결과문. 있으면 예시로 넣는다(few-shot)."""
    task = catalog.tasks()[task_type]
    decisions = tuple(decisions)
    names = {"document_type": document_type or "글"}
    lines = directives(decisions, unresolved_slots)
    output = lines.pop(_OUTPUT, "")
    meanings = known_meanings(decisions)
    # 템플릿에서 온 뜻은 이번 요청에 없는 말일 수 있다.
    asked_about = {found.expression for found in find_expressions(request.instruction)}
    values = {
        "role": Template(task.role).substitute(names),
        "task": Template(task.instruction).substitute(names),
        "directives": _bullets([*lines.values(), *added]),
        "principles": _bullets(task.principles),
        "style": style_guide(document_type, decisions, request.instruction),
        "output": output,
        "examples": _examples(task, decisions),
        "reference": _shorten(reference or ""),
        "definitions": _bullets(f'요청의 "{e}"는 "{m}"라는 뜻입니다.' for e, m in meanings.items() if e in asked_about),
        "instruction": revised_instruction(request.instruction, decisions),
        "document": request.document or "",
    }
    # 값이 없는 변수가 있는 블록은 뺀다. 치환 전에 나누므로 원문 속 빈 줄은 영향을 주지 않는다.
    blocks = [Template(b) for b in catalog.template(request.target_model).strip().split("\n\n")]
    return "\n\n".join(
        b.substitute(values) for b in blocks if all(values[name] for name in b.get_identifiers())
    )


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


def _shorten(text: str) -> str:
    """긴 결과문은 앞부분만 넣는다. 문장 중간에서 끊지 않는다."""
    if len(text) <= _REFERENCE:
        return text
    head = text[:_REFERENCE]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)|\n", head)]
    return f"{head[: ends[-1]].rstrip() if ends else head}\n(뒷부분 생략)"


def revised_instruction(instruction: str, decisions: Iterable[SlotDecision]) -> str:
    """모호한 표현을 정한 뜻으로 고친 지시문."""
    return revise(instruction, known_meanings(decisions))


def known_meanings(decisions: Iterable[SlotDecision]) -> dict[str, str]:
    """모호한 표현 -> 정해진 뜻"""
    return {e: d.value for d in decisions if d.value and (e := expression_of(d.slot))}


def directives(
    decisions: Iterable[SlotDecision], unresolved_slots: Iterable[str]
) -> dict[str, str]:
    """조건 이름 -> 지침 문장. 뜻을 모르는 표현도 포함한다."""
    known = {d.slot: directive(d.slot, d.value) for d in decisions if d.value}
    return known | {slot: directive(slot, None) for slot in unresolved_slots if expression_of(slot)}


def directive(slot: str, value: str | None) -> str:
    """조건 하나를 AI가 따를 문장으로 바꾼다. value가 None이면 뜻을 아직 모르는 표현이다."""
    if expression := expression_of(slot):
        sentences = catalog.directives()[_EXPRESSION]
        if value in sentences:
            return sentences[value]
        return Template(sentences["*" if value else "?"]).substitute(expression=expression, value=value)
    sentences = catalog.directives()[slot]
    return sentences.get(value) or Template(sentences["*"]).substitute(value=value)


def expression_of(slot: str) -> str | None:
    """표현:깔끔하게 -> 깔끔하게. 다른 조건이면 None."""
    kind, _, expression = slot.partition(":")
    return expression if kind == _EXPRESSION and expression else None
