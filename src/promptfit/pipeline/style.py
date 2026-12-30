"""어색한 AI 문체를 막는 기준을 글 종류와 정한 조건에 맞춰 고른다."""

import re
from collections.abc import Iterable

from ..contracts.pipeline import SlotDecision
from . import catalog

INTRO = (
    "AI가 쓴 한국어는 뜻은 맞아도 관공서 문서처럼 딱딱해지기 쉽습니다. "
    "한국 사람이 직접 공들여 쓴 글처럼 읽히게 합니다. 말투와 문장 끝은 지침을 따릅니다."
)
CHECK = "다 쓴 뒤 이 기준에 걸리는 문장이 있는지 한 문장씩 확인해 고치고, 완성된 글만 출력합니다."


def style_guide(
    task_type: str, document_type: str | None, decisions: Iterable[SlotDecision], instruction: str
) -> str:
    """템플릿에 넣을 문체 기준. 맞춤법만 고치는 작업이면 빈 문자열."""
    style = catalog.style()
    wanted = " ".join([instruction, *(d.value for d in decisions if d.value)])
    if style.unless.search(wanted):
        return ""
    kind = document_type or "*"
    feature = "글 생성" if task_type == catalog.WRITING else "원문 수정"

    def allowed(unless: re.Pattern[str] | None) -> bool:
        return unless is None or not unless.search(wanted)

    lines = [
        rule.text
        for rule in style.rules
        if (not rule.only or kind in rule.only)
        and kind not in rule.excluded
        and rule.feature in (None, feature)
        and allowed(rule.unless)
    ]
    sample = next((s for s in style.samples if kind in s.kinds and allowed(s.unless)), None)
    parts = [INTRO, *(f"- {line}" for line in lines)]
    if sample:
        parts += [
            "보기입니다. 쓰는 방식만 참고하고 내용은 가져오지 않습니다.",
            f"- 딱딱함: {sample.stiff}",
            f"- 자연스러움: {sample.natural}",
        ]
    return "\n".join([*parts, CHECK])
