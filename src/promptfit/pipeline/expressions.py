"""지시문에서 모호한 표현을 찾고, 뜻이 정해지면 그 자리를 구체적인 말로 고친다.

표현 사전에 있는 말은 활용형까지 찾는다("깔끔하게" -> 깔끔하고, 깔끔한 글).
사전에 없는 말도 "~하게 고쳐줘"처럼 방식을 나타내면 후보로 잡아 뜻을 직접 묻는다.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from . import catalog

# 사전의 표현이 왼쪽으로 끝나면 오른쪽 활용형도 함께 찾는다.
_ENDINGS = {
    "하게": ("하고", "하며", "하면서", "하도록", "하면", "했으면"),
    "럽게": ("럽고", "럽도록", "러우면", "러웠으면"),
    "있게": ("있고", "있도록", "있으면", "있었으면"),
    "되게": ("되고", "되도록", "됐으면"),
    " 좋게": (" 좋고", " 좋도록", " 좋았으면"),
    "쉽게": ("쉽고", "쉽도록", "쉬웠으면"),
    "적으로": ("적이고", "적이면", "적이었으면"),
}
# "깔끔한 글"은 글의 모습을 말하지만 "간단한 인사말"은 아니므로, 꾸미는 말은 뒤의 명사까지 본다.
_ADJECTIVES = {
    "하게": "한",
    "럽게": "러운",
    "있게": "있는",
    "되게": "된",
    " 좋게": " 좋은",
    "쉽게": "쉬운",
    "적으로": "적인",
    "처럼": " 같은",
}
_TEXT_NOUN = r"(?=\s*(?:글|문장|문체|말투|느낌|스타일|분위기|표현|문서|보고서|기획서|자소서|메일|말로|걸로|버전|쪽으로))"
_ANY_NOUN = r"(?=\s*[가-힣A-Za-z])"  # 이미지는 "귀여운 고양이"처럼 무엇을 꾸며도 그림의 모습이다.
_START = r"(?:(?<![가-힣])|(?<=더)|(?<=좀))"

_VERB = r"(?:고쳐|고치|바꿔|바꾸|다듬|써|쓰|작성|정리|요약|수정|만들|교정|손봐|해\s?줘|해\s?주|부탁)"
_UNKNOWN = re.compile(
    rf"{_START}([가-힣]*[가-힣](?:하게|스럽게|롭게|럽게|답게|되게|나게|처럼|적으로)|[가-힣]{{2,}}\s?있게)"
    rf"(?=[^.,\n]{{0,8}}?{_VERB})"
)
_IMAGE_VERB = r"(?:그려|그리|만들|생성|디자인|뽑|제작|바꿔|바꾸|고쳐|수정|보정|표현|찍|해\s?줘|해\s?주|부탁)"
_UNKNOWN_IMAGE = re.compile(
    rf"{_START}([가-힣]*[가-힣](?:하게|스럽게|롭게|럽게|답게)|[가-힣]{{2,}}\s?있게)"
    rf"(?=[^.,\n]{{0,12}}?{_IMAGE_VERB})"
)
# 그대로 그릴 수 있는 말이거나 그림의 모습이 아닌 말이다.
_NOT_VAGUE_IMAGE = re.compile(
    r"^(?:진하게|연하게|투명하게|선명하게|흐릿하게|하얗게|동일하게|똑같게|비슷하게|정확하게|가능하게|다양하게|나란하게|둥글게|행복하게)$"
    r"|수\s?있게$"
)
# 말투 조건으로 처리하는 말이거나, 방식이 아니라 범위와 정도를 나타내는 말이다.
_NOT_VAGUE = re.compile(
    r"정중|공손|친근|부드럽|격식|전문적|학술적|수\s?있게$"
    r"|^(?:동일하게|비슷하게|꼼꼼하게|가능하게|필요하게|이처럼|그처럼|위처럼|아래처럼|지금처럼|원문처럼|예시처럼"
    r"|전체적으로|전반적으로|기본적으로|부분적으로|최종적으로|추가적으로|개별적으로|집중적으로|우선적으로|일반적으로)$"
)
# 뒤에 바로 동사가 올 수 있는 형태만 다른 말로 바꾼다. 나머지는 뜻을 괄호로 붙인다.
_BEFORE_VERB = re.compile(r"(?:게|히|로|서|럼|이|듯|껏)$")
_READY_FOR_VERB = re.compile(r"(?:게|로|이|서|며|만|고|럼)$")


@dataclass(frozen=True)
class Found:
    start: int
    end: int
    text: str
    expression: str  # 사전의 대표형. 사전에 없으면 지시에 쓴 말 그대로


def find_expressions(instruction: str, image: bool = False) -> tuple[Found, ...]:
    """지시에 나온 순서대로 반환한다. 같은 표현이 여러 번 나오면 모두 포함한다."""
    known = [
        Found(m.start(), m.end(), m.group(), _forms(image)[_key(m.group())])
        for m in _known_pattern(image).finditer(instruction)
    ]
    pattern, skip = (_UNKNOWN_IMAGE, _NOT_VAGUE_IMAGE) if image else (_UNKNOWN, _NOT_VAGUE)
    unknown = [
        Found(m.start(1), m.end(1), m.group(1), m.group(1))
        for m in pattern.finditer(instruction)
        if not skip.search(m.group(1))
        and all(m.end(1) <= k.start or k.end <= m.start(1) for k in known)
    ]
    return tuple(sorted(known + unknown, key=lambda found: found.start))


def revise(instruction: str, meanings: Mapping[str, str], image: bool = False) -> str:
    """뜻이 정해진 표현만 고친다. 예: 자연스럽게 다듬어 줘 -> 번역투와 어색한 표현 없이 다듬어 줘"""
    for found in reversed(find_expressions(instruction, image)):
        if meaning := meanings.get(found.expression):
            spec = catalog.ambiguous_expressions(image).get(found.expression)
            if spec and meaning in spec.meanings and _BEFORE_VERB.search(found.text):
                new = meaning if _READY_FOR_VERB.search(meaning) else f"{meaning}해서"
            else:
                new = f"{found.text}({meaning})"
            instruction = instruction[: found.start] + new + instruction[found.end :]
    return instruction


@cache
def _forms(image: bool) -> dict[str, str]:
    """띄어쓰기를 없앤 모든 형태 -> 대표형"""
    return {_key(form): expression for form, expression, _ in _all_forms(image)}


@cache
def _known_pattern(image: bool) -> re.Pattern[str]:
    # 긴 표현부터 찾아야 "읽기 쉽게"가 "쉽게"로 잡히지 않는다.
    forms = sorted(_all_forms(image), key=lambda item: len(item[0]), reverse=True)
    noun = _ANY_NOUN if image else _TEXT_NOUN
    parts = [
        r"\s*".join(map(re.escape, form.split())) + (noun if adjective else "")
        for form, _, adjective in forms
    ]
    return re.compile(f"{_START}(?:{'|'.join(parts)})")


@cache
def _all_forms(image: bool) -> tuple[tuple[str, str, bool], ...]:
    """(형태, 대표형, 명사를 꾸미는 형태인지)"""
    forms = []
    for item in catalog.ambiguous_expressions(image).values():
        for base in (item.expression, *item.variants):
            forms.append((base, item.expression, False))
            for ending, others in _ENDINGS.items():
                if base.endswith(ending):
                    stem = base.removesuffix(ending)
                    forms += [(stem + other, item.expression, False) for other in others]
            for ending, other in _ADJECTIVES.items():
                if base.endswith(ending):
                    forms.append((base.removesuffix(ending) + other, item.expression, True))
    return tuple(forms)


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text)
