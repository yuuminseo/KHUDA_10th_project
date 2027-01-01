"""저장해 둔 템플릿의 재사용: 새 요청에 맞는 키워드를 찾고, 템플릿에 남길 조건과 예시로 넣을 결과문을 고른다."""

import re
from collections.abc import Iterable

from ..contracts.memory import TemplateKeyword
from ..contracts.pipeline import SlotDecision
from . import catalog, image
from .assembly import expression_of
from .decision import is_guess

# 지침으로 쓰이지만 그 글에만 맞는 내용이라 다음 글에 다시 쓰면 안 되는 조건
_CONTENT = {catalog.TOPIC, catalog.DETAILS, "기한", "참고 자료"}
_SIMILAR = 0.5  # 두 글자씩 잘라 비교했을 때 이만큼 겹치면 비슷한 요청으로 본다.
_ROUTINE = re.compile(
    r"(?:요약|정리|다듬|고쳐|고치|바꿔|바꾸|교정|수정|작성|써|만들|그려|부탁|해\s?줘|해\s?주)\S*"
    r"|(?:^|\s)(?:이|그|저|좀|이번|위)(?=\s)"
)


def conditions(task_type: str, decisions: Iterable[SlotDecision]) -> dict[str, str]:
    """다시 쓸 조건. 기본값과 원본 글로 추정한 값은 다음 글에서 새로 정하므로 뺀다."""
    return {
        d.slot: d.value
        for d in decisions
        if d.value and not is_guess(d) and _reusable(task_type, d.slot)
    }


def _reusable(task_type: str, slot: str) -> bool:
    if expression_of(slot):
        return True
    if task_type == catalog.IMAGE:
        return slot in image.LOOK
    return slot in catalog.directives() and slot not in _CONTENT


def written_keyword(instruction: str, keywords: Iterable[TemplateKeyword]) -> str | None:
    """지시문에 키워드를 그대로 적었거나 전과 똑같은 요청이면 그 키워드. 예: "수업 요약해줘" -> 수업 요약"""
    keywords, text = tuple(keywords), _squeeze(instruction)
    for keyword in keywords:
        if text in map(_squeeze, keyword.instructions):
            return keyword.keyword
    found = [k.keyword for k in keywords if _squeeze(k.keyword) in text]
    return max(found, key=len, default=None)


def similar_keyword(instruction: str, keywords: Iterable[TemplateKeyword]) -> str | None:
    """LLM을 쓸 수 없을 때, 전에 한 요청이나 키워드와 겹치는 말이 가장 많은 키워드."""
    wanted = _pairs(instruction)
    best, score = None, 0.0
    for keyword in keywords:
        for text in (keyword.keyword, *keyword.instructions):
            pairs = _pairs(text)
            if wanted and pairs:
                overlap = len(wanted & pairs) / min(len(wanted), len(pairs))
                if overlap > score:
                    best, score = keyword.keyword, overlap
    return best if score >= _SIMILAR else None


def _pairs(text: str) -> set[str]:
    """"요약해 줘"처럼 어느 요청에나 있는 말을 빼고 두 글자씩 자른다."""
    words = re.findall(r"[가-힣A-Za-z0-9]+", _ROUTINE.sub(" ", text))
    return {word[i : i + 2] for word in words for i in range(len(word) - 1)}


def _squeeze(text: str) -> str:
    return "".join(text.split()).casefold()
