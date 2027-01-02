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
_START = r"(?:(?<![가-힣])|(?<=더)|(?<=좀))"

_VERB = r"(?:고쳐|고치|바꿔|바꾸|다듬|써|쓰|작성|정리|요약|수정|만들|교정|손봐|해\s?줘|해\s?주|부탁)"
_UNKNOWN = re.compile(
    rf"{_START}([가-힣]*[가-힣](?:하게|스럽게|롭게|럽게|답게|되게|나게|처럼|적으로)|[가-힣]{{2,}}\s?있게)"
    rf"(?=[^.,\n]{{0,8}}?{_VERB})"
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


def find_expressions(instruction: str) -> tuple[Found, ...]:
    """지시에 나온 순서대로 반환한다. 같은 표현이 여러 번 나오면 모두 포함한다."""
    known = [
        Found(m.start(), m.end(), m.group(), _forms()[_key(m.group())])
        for m in _known_pattern().finditer(instruction)
    ]
    unknown = [
        Found(m.start(1), m.end(1), m.group(1), m.group(1))
        for m in _UNKNOWN.finditer(instruction)
        if not _NOT_VAGUE.search(m.group(1))
        and all(m.end(1) <= k.start or k.end <= m.start(1) for k in known)
    ]
    return tuple(sorted(known + unknown, key=lambda found: found.start))


def revise(instruction: str, meanings: Mapping[str, str]) -> str:
    """뜻이 정해진 표현만 고친다. 예: 자연스럽게 다듬어 줘 -> 번역투를 고쳐서 다듬어 줘"""
    for found in reversed(find_expressions(instruction)):
        if meaning := meanings.get(found.expression):
            if _is_choice(found.expression, meaning) and _BEFORE_VERB.search(found.text):
                new = meaning if _READY_FOR_VERB.search(meaning) else f"{meaning}해서"
            else:
                new = f"{found.text}({meaning})"
            instruction = instruction[: found.start] + new + instruction[found.end :]
    return instruction


def _is_choice(expression: str, meaning: str) -> bool:
    """사전의 선택지인지. 사용자가 직접 쓴 뜻은 표현 뒤에 괄호로 붙인다."""
    spec = catalog.ambiguous_expressions().get(expression)
    if spec is None:
        return False
    forms = {form for forms in catalog.document_forms().values() for form in forms}
    return meaning in spec.meanings or (spec.form and meaning in forms)


@cache
def _forms() -> dict[str, str]:
    """띄어쓰기를 없앤 모든 형태 -> 대표형"""
    return {_key(form): expression for form, expression, _ in _all_forms()}


@cache
def _known_pattern() -> re.Pattern[str]:
    # 긴 표현부터 찾아야 "읽기 쉽게"가 "쉽게"로 잡히지 않는다.
    forms = sorted(_all_forms(), key=lambda item: len(item[0]), reverse=True)
    parts = [
        r"\s*".join(map(re.escape, form.split())) + (_TEXT_NOUN if adjective else "")
        for form, _, adjective in forms
    ]
    return re.compile(f"{_START}(?:{'|'.join(parts)})")


@cache
def _all_forms() -> tuple[tuple[str, str, bool], ...]:
    """(형태, 대표형, 명사를 꾸미는 형태인지)"""
    forms = []
    for item in catalog.ambiguous_expressions().values():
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
