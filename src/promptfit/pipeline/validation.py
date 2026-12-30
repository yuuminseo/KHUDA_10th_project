"""6단계. 슬롯 누락과 원래 요청과의 충돌을 규칙으로 검사한다."""

from collections.abc import Iterable

from ..contracts.pipeline import PromptMode, PromptRequest, SlotDecision, ValidationIssue
from . import catalog
from .analysis import Analysis, fits_other_mode
from .assembly import directive, revised_instruction

_LONG_INSTRUCTION = 300  # 이보다 긴 지시에는 원본 글이 섞여 있을 가능성이 높다.


def validate(
    prompt: str,
    request: PromptRequest,
    task_type: str,
    decisions: Iterable[SlotDecision],
    analysis: Analysis,
) -> tuple[ValidationIssue, ...]:
    issues = []
    decisions = tuple(decisions)
    if revised_instruction(request.instruction, decisions) not in prompt:
        issues.append(ValidationIssue(message="지시문이 프롬프트에 그대로 들어 있지 않습니다."))
    if request.document and request.document not in prompt:
        issues.append(ValidationIssue(message="원본 글이 프롬프트에 그대로 들어 있지 않습니다."))

    values = {d.slot: d.value for d in decisions}
    for slot, value in values.items():
        if value and directive(slot, value) not in prompt:
            issues.append(ValidationIssue(slot=slot, message="정한 조건의 지침이 프롬프트에 없습니다."))
    for slot, requested in analysis.explicit_slots.items():
        if values.get(slot) != requested:
            issues.append(
                ValidationIssue(slot=slot, message=f'요청에 적은 "{requested}"와 다르게 반영됐습니다.')
            )
    if task_type != catalog.WRITING and request.document is None:
        issues.append(
            ValidationIssue(message="원본 문서를 찾지 못했습니다. 문서와 지시문을 함께 넣어 주세요.")
        )
    elif request.mode is None and request.document is None and len(request.instruction) > _LONG_INSTRUCTION:
        issues.append(ValidationIssue(message="입력에서 원본 문서와 지시문을 나누지 못했습니다."))
    if fits_other_mode(request.instruction, request.mode):
        generating = request.mode is PromptMode.GENERATE
        kind, other = ("글을 고치는", "원문 수정") if generating else ("새 글을 쓰는", "글 생성")
        message = f'{kind} 요청으로 보입니다. "{other}"에서 만들면 더 잘 맞습니다.'
        issues.append(ValidationIssue(message=message))
    elif analysis.task_confidence < 1:
        issues.append(ValidationIssue(message=f'작업 유형이 "{task_type}"인지 확인이 필요합니다.'))
    return tuple(issues)
