"""이미지 생성 요청의 분석과 조립. 순서는 글과 같고, 묻는 것과 템플릿만 다르다.

이미지는 이 도구가 만들지 않는다. 만든 프롬프트를 ChatGPT나 Gemini에 넣어 만든다.
"""

import re
from collections.abc import Iterable
from string import Template

from ..contracts.pipeline import (
    PromptMode,
    PromptRequest,
    SlotDecision,
    TargetModel,
    expression_slot,
)
from . import catalog
from .expressions import find_expressions

EDIT = "이미지 수정"
TEXT, NO_TEXT = "넣을 글자", "글자 없이"
CONTENT = ("대상", "전달할 내용", "장면 순서", "이름", "상징")
LOOK = ("스타일", "구도", "색감", "용도와 비율")  # 내용을 먼저 묻고 마지막에 묻는 조건
HOW_TO_SHOW = ("색과 빛으로", "크기와 구도로", "표정과 자세로")  # 사전에 없는 표현의 선택지

_PICTURE = r"(?:사진|그림|이미지|일러스트|포스터|로고|캐릭터|아이콘|만화|배경화면)"
_EXISTING = re.compile(rf"(?:^|\s)(?:이|위|위의|첨부한?|올린|기존|원본|아까|방금)\s*(?:\S+\s)?{_PICTURE}")
_CHANGE = re.compile(r"바꿔|바꾸|고쳐|수정|지워|없애|제거|보정|합성|누끼|복원|업스케일|화질")
_CREATE = re.compile(r"만들|그려|생성|디자인해|제작|뽑아")
_REFERENCE = re.compile(r"참고|바탕으로|토대로|따라")
_QUOTED = re.compile(r"[\"“”'‘’]([^\"“”'‘’\n]{1,80})[\"“”'‘’]")
_ROUTINE = re.compile(
    r"(?:만들|그려|그리|생성|디자인|제작|뽑아|바꿔|고쳐|부탁|해\s?줘|해\s?주)\S*|(?:그림|이미지|느낌|스타일|버전|하나|한\s?장)\S*"
)
_WORDS = 3  # 그릴 것을 이만큼 적었으면 무엇을 그릴지 다시 묻지 않는다.
_MANY_WORDS = 8  # 글자나 장면을 따로 물어야 하는 종류는 더 자세히 적었을 때만 넘어간다.


def find_type(instruction: str) -> str | None:
    """이미지 종류. 목록에 없는 이미지는 None이고, 어느 이미지에나 맞는 질문을 쓴다."""
    existing = _EXISTING.search(instruction) and not _REFERENCE.search(instruction)
    if existing or (_CHANGE.search(instruction) and not _CREATE.search(instruction)):
        return EDIT
    found = [
        (instruction.rfind(word), name)
        for name, words in catalog.image_types().items()
        for word in words
        if word in instruction
    ]
    return max(found)[1] if found else None


def quoted_text(instruction: str, image_type: str | None) -> str | None:
    """그림에 넣으라고 따옴표로 적은 글자. 여러 개면 줄을 나눈다."""
    asks_text = TEXT in catalog.image_interview().kind(image_type).asks
    if asks_text or re.search(r"[\"”'’]\s*(?:이?라고|이?라는|글자|글씨|문구)", instruction):
        return "\n".join(m.strip() for m in _QUOTED.findall(instruction) if m.strip()) or None
    return None


def notices(target_model: TargetModel, image_type: str | None, instruction: str) -> list[str]:
    """프롬프트를 넣기 전에 사용자가 알아야 할 것."""
    found = []
    if target_model is TargetModel.CLAUDE:
        found.append(
            "Claude는 사진이나 그림 파일을 고치지 못합니다. ChatGPT나 Gemini에서 만들어 주세요."
            if image_type == EDIT
            else "Claude는 사진이나 세밀한 그림을 만들지 못해 단순한 도안(SVG)으로 그립니다."
        )
    elif image_type == EDIT and not re.search(r"아까|방금", instruction):
        found.append("고칠 이미지를 입력창에 함께 첨부해 주세요.")
    return found


def plan_questions(
    instruction: str,
    image_type: str | None,
    explicit: dict[str, str],
    expressions: tuple[str, ...],
    followup: bool,
) -> dict[str, catalog.QuestionSpec]:
    """이미지 종류에 맞는 질문을 고르고, 지시에 이미 적은 것은 뺀다."""
    plan = catalog.image_interview()
    kind = plan.kind(image_type)
    settled = set(explicit)
    words = _content_words(instruction, explicit)
    simple = "대상" in kind.asks and not {TEXT, "장면 순서"} & set(kind.asks)
    if followup or words >= (_WORDS if simple else _MANY_WORDS):
        settled.update(CONTENT)
    if followup:  # "다시 그려줘"는 같은 대화의 앞 그림을 이어 간다.
        settled.update((*LOOK, TEXT, "배경"))
    if expressions:
        settled.add("색감")  # "감성적으로"의 뜻이 곧 빛과 색이다.
    questions = {slot: plan.question(slot, kind) for slot in kind.asks if slot not in settled}
    return {
        slot: q for slot, q in questions.items() if not (q.already and q.already.search(instruction))
    }


def _content_words(instruction: str, explicit: dict[str, str]) -> int:
    """그릴 내용을 적은 낱말 수. 모호한 표현, 이미 알아낸 조건, "그려 줘" 같은 말은 세지 않는다."""
    chars = list(instruction)
    for found in find_expressions(instruction, image=True):
        chars[found.start : found.end] = " " * (found.end - found.start)
    text = _ROUTINE.sub(" ", "".join(chars))
    for value in explicit.values():
        text = re.sub(rf"{re.escape(value)}[가-힣]*", " ", text)
    for words in catalog.image_types().values():
        for word in words:
            text = text.replace(word, " ")
    return len([w for w in re.findall(r"[가-힣A-Za-z0-9]+", text) if len(w) > 1])


def assemble_image(
    request: PromptRequest,
    decisions: Iterable[SlotDecision],
    unresolved_slots: Iterable[str],
    image_type: str | None,
    instruction: str,
) -> str:
    values = {d.slot: d.value for d in decisions if d.value}
    vague = [slot for slot in values if slot.startswith(expression_slot(""))]

    def lines(slots: Iterable[str]) -> str:
        return "\n".join(image_line(slot, values[slot]) for slot in slots if slot in values)

    task = catalog.tasks()[catalog.IMAGE]
    principles = task.principles[:1] if image_type == EDIT else task.principles
    constraints = [*principles, *catalog.image_interview().kind(image_type).directives]
    if blanks := [s for s in unresolved_slots if not s.startswith(expression_slot(""))]:
        constraints.append(f"아직 정하지 않은 것은 지어내지 말고 자리만 비워 둡니다: {', '.join(blanks)}")
    variables = {
        "task": task.instruction,
        "instruction": instruction,
        "change": lines(["바꿀 것"]),
        "keep": lines(["그대로 둘 것"]),
        "purpose": lines(["용도와 비율"]),
        "scene": lines(["배경"]),
        "subject": lines(CONTENT),
        "details": lines(["스타일", "구도", "색감", *vague]),
        "text": lines([TEXT]),
        "document": request.document or "",
        "constraints": "\n".join(f"- {line}" for line in constraints),
    }
    template = catalog.template(PromptMode.IMAGE, request.target_model)
    blocks = [Template(b) for b in template.strip().split("\n\n")]
    return "\n\n".join(
        b.substitute(variables) for b in blocks if all(variables[n] for n in b.get_identifiers())
    )


def image_line(slot: str, value: str) -> str:
    """조건 하나를 프롬프트에 넣을 줄로 바꾼다."""
    if slot == TEXT:
        if value == NO_TEXT:
            return "글자가 하나도 없는 그림입니다."
        rows = [row.strip().strip("\"“”") for row in re.split(r"\n|\s/\s", value)]
        quoted = "\n".join(f'"{row}"' for row in rows if row)
        return f"아래 글자를 맞춤법과 띄어쓰기까지 그대로 넣고, 다른 글자는 더하지 않습니다.\n{quoted}"
    if slot.startswith(expression_slot("")):
        return f"느낌: {value}"
    if slot in ("바꿀 것", "그대로 둘 것", "용도와 비율", "배경", "대상"):
        return value
    return f"{slot}: {value}"
