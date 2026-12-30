"""답변 검사의 1차 처리. 타겟 AI의 답변을 원본 문서와 규칙으로 비교한다.

숫자, 분량, 문장 끝처럼 확실한 것만 여기서 찾고, 뜻이 달라졌는지는 judge.py가 확인한다.
"""

import re
from collections import Counter

from ..contracts.answer import AnswerCheck, AnswerCheckRequest, AnswerFinding, FindingKind
from . import catalog

_MIN_SENTENCE = 8  # 제목이나 "감사합니다"처럼 짧은 줄은 LLM에 묻지 않는다.
# 그래픽카드 없는 노트북에서 1,000자를 읽는 데 약 14초가 걸린다. 같은 글은 두 번째부터 다시 읽지 않는다.
_WHOLE = 1000  # 이보다 긴 문서는 문장마다 관련 있는 부분만 골라 읽힌다.
_EXCERPT = 500
_CHUNK = 150

_SENTENCE = re.compile(r"[^\n]+?(?:[.!?]+[\"'”’)\]]*(?=\s|$)|(?=\n)|$)")
_LIST_MARK = re.compile(r"^[ \t]*(?:#+|[-*•>]|\d{1,2}[.)])[ \t]+", re.MULTILINE)
_EMPHASIS = re.compile(r"\*\*|__|`+")

_SCALE = {"조": 10**12, "억": 10**8, "만": 10**4, "천": 1000, "백": 100}
_DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?"
_NUMBER = re.compile(
    rf"(?P<value>(?:{_DIGITS}\s?[조억만천백](?!큼)\s?)*(?:{_DIGITS})?)(?<=[\d조억만천백\s])"
    r"(?P<unit>\s?(?:%|퍼센트|원|명|개월|개|시간|교시|시|분|초|회|장|쪽|년|월|일|주|곳|건|배|번|점|권|층|인승|자))?"
)
_PART = re.compile(rf"({_DIGITS})\s?([조억만천백])?")
# 글로 쓴 수. "두 곳"을 "2곳"으로 바꿔 쓴 것은 문제가 아니다.
_WORDS = {
    1: "한|하나", 2: "두|둘", 3: "세|셋|석", 4: "네|넷|넉", 5: "다섯", 6: "여섯", 7: "일곱",
    8: "여덟", 9: "아홉", 10: "열", 1000: "천", 10000: "만",
}  # fmt: skip

_LENGTH_RATIO = {
    "원문과 비슷하게": (0.7, 1.3),
    "원문보다 짧게": (0, 0.99),
    "원문보다 길게": (1.01, float("inf")),
    "원문의 절반 정도": (0.35, 0.65),
}
_LIMIT = re.compile(
    r"(?P<count>\d[\d,]*|한|두|세|네|다섯)\s*(?P<unit>글자|자|줄|문장|문단)\s*(?P<bound>이내|이하|이상)?"
)
_COUNT_WORDS = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5}
_STYLE_NAMES = {"니다": "~습니다", "요": "~해요", "다": "~다"}


def check_answer(request: AnswerCheckRequest) -> AnswerCheck:
    document, answer = _plain(request.document), _plain(request.answer)
    findings = [
        *_numbers(document, answer, request.task_type),
        *_length(document, answer, _wanted_length(request.conditions)),
        *_endings(document, answer, request.conditions.get("말투")),
    ]
    return AnswerCheck(
        findings=tuple(findings),
        # 새로 쓰는 글에는 원본에 없는 내용이 들어가는 것이 당연하다.
        sentences=()
        if request.task_type == catalog.WRITING
        else tuple(dict.fromkeys(_changed_sentences(document, answer))),
    )


def excerpt(document: str, sentence: str) -> str:
    """문서가 길면 문장과 관련 있는 부분만 원래 순서대로 고른다."""
    if len(document) <= _WHOLE:
        return document
    chunks = [""]
    for part in split_sentences(document):
        if chunks[-1] and len(chunks[-1]) + len(part) > _CHUNK:
            chunks.append("")
        chunks[-1] = f"{chunks[-1]} {part}".strip()[:_EXCERPT]
    chosen: set[int] = set()
    size = 0
    for i in sorted(range(len(chunks)), key=lambda i: -_overlap(sentence, chunks[i])):
        if size + len(chunks[i]) <= _EXCERPT:
            chosen.add(i)
            size += len(chunks[i])
    return "\n".join(chunks[i] for i in sorted(chosen))


def closest(document: str, sentence: str) -> str | None:
    """사용자가 비교해 볼 수 있게 원본에서 가장 비슷한 문장을 찾는다."""
    best = max(split_sentences(_plain(document)), key=lambda s: _overlap(sentence, s), default=None)
    return best if best and _overlap(sentence, best) >= 0.25 else None


def split_sentences(text: str) -> list[str]:
    return [s for m in _SENTENCE.finditer(text) if (s := m.group().strip())]


def _plain(text: str) -> str:
    return _EMPHASIS.sub("", _LIST_MARK.sub("", text)).strip()


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _overlap(sentence: str, text: str) -> float:
    """문장의 두 글자 조각 중 글에도 있는 비율."""
    squeezed = _squeeze(sentence)
    pairs = {squeezed[i : i + 2] for i in range(len(squeezed) - 1)}
    target = _squeeze(text)
    return sum(pair in target for pair in pairs) / (len(pairs) or 1)


def _changed_sentences(document: str, answer: str) -> list[str]:
    source = _squeeze(document)
    return [
        s
        for s in split_sentences(answer)
        if len(_squeeze(s)) >= _MIN_SENTENCE and _squeeze(s) not in source
    ]


# --- 숫자 ---


def _find_numbers(text: str) -> dict[float, str]:
    """값과 글에 쓰인 모양. "350만 원"과 "3,500,000원"은 같은 값이다."""
    found: dict[float, str] = {}
    for match in _NUMBER.finditer(text):
        parts = _PART.findall(match["value"])
        if parts:
            value = sum(float(n.replace(",", "")) * _SCALE.get(unit, 1) for n, unit in parts)
            found.setdefault(value, match.group().strip())
    return found


def _written_in_words(value: float, text: str) -> bool:
    words = _WORDS.get(int(value)) if value == int(value) else None
    return bool(words and re.search(rf"(?<![가-힣])(?:{words})(?=\s?[가-힣])", text))


def _numbers(document: str, answer: str, task_type: str | None) -> list[AnswerFinding]:
    before, after = _find_numbers(document), _find_numbers(answer)
    findings = []
    if added := [n for n in after if n not in before and not _written_in_words(n, document)]:
        shown = tuple(after[n] for n in added)
        findings.append(
            AnswerFinding(
                kind=FindingKind.NUMBER,
                message=f"원본에 없는 숫자가 있습니다: {', '.join(shown)}",
                sentences=tuple(
                    s for s in split_sentences(answer) if any(n in _find_numbers(s) for n in added)
                ),
            )
        )
    # 요약이나 새 글에서는 숫자를 빼는 것이 자연스럽다.
    if task_type not in (catalog.SUMMARY, catalog.WRITING):
        missing = [n for n in before if n not in after and not _written_in_words(n, answer)]
        if missing:
            shown = ", ".join(before[n] for n in missing)
            findings.append(
                AnswerFinding(kind=FindingKind.NUMBER, message=f"원본의 숫자가 답변에 없습니다: {shown}")
            )
    return findings


# --- 분량 ---

_SUBMISSION_LENGTH = re.compile(r"\d[\d,]*\s*자(?:\s*(?:이내|이하|이상|내외|정도))?(?![가-힣])")


def _wanted_length(conditions: dict[str, str]) -> str | None:
    """직접 적은 제출 조건에 글자 수가 있으면 그것도 확인한다. 예: "700자 이내, 참고문헌 포함"."""
    written = _SUBMISSION_LENGTH.search(conditions.get("제출 조건", ""))
    return written.group() if written else conditions.get("분량")


def _length(document: str, answer: str, condition: str | None) -> list[AnswerFinding]:
    if condition is None:
        return []
    if condition in _LENGTH_RATIO:
        low, high = _LENGTH_RATIO[condition]
        ratio = len(_squeeze(answer)) / (len(_squeeze(document)) or 1)
        ok, actual = low <= ratio <= high, f"원본의 {ratio:.0%}"
    elif limit := _LIMIT.search(condition):
        word, unit = limit["count"], limit["unit"]
        target = _COUNT_WORDS.get(word) or int(word.replace(",", ""))
        count = {
            "줄": lambda: len(re.findall(r"^.*\S.*$", answer, re.MULTILINE)),
            "문장": lambda: len(split_sentences(answer)),
            "문단": lambda: len(re.split(r"\n\s*\n", answer)),
        }.get(unit, lambda: len(answer))()
        if limit["bound"] == "이상":
            ok = count >= target
        elif limit["bound"] or unit not in ("자", "글자"):
            ok = count <= target
        else:
            ok = 0.8 * target <= count <= 1.2 * target
        actual = f"{count:,}{unit}"
    else:  # "A4 1장"처럼 글자로 셀 수 없는 분량
        return []
    if ok:
        return []
    message = f'분량이 "{condition}"와 다릅니다. 지금은 {actual}입니다.'
    return [AnswerFinding(kind=FindingKind.LENGTH, message=message)]


# --- 문장 끝 ---


def _style(sentence: str) -> str | None:
    end = re.sub(r"[^가-힣]+$", "", sentence)
    if not re.search(r"[.!?]", sentence[len(end) :]):  # 제목이나 목록
        return None
    if end.endswith(("니다", "니까")):
        return "니다"
    return next((style for style in ("요", "다") if end.endswith(style)), None)


def _endings(document: str, answer: str, condition: str | None) -> list[AnswerFinding]:
    if condition is None:
        return []
    compact = _squeeze(condition)
    if condition == "원문의 말투 유지":
        styles = Counter(style for s in split_sentences(document) if (style := _style(s)))
        if not styles:
            return []
        style, count = styles.most_common(1)[0]
        if count < 0.8 * styles.total():  # 원본에도 여러 말투가 섞여 있다
            return []
        allowed = {style}
    elif compact == "존댓말":
        allowed = {"니다", "요"}
    elif compact == "반말":
        allowed = {"다"}
    elif compact.endswith("체"):
        allowed = {"니다" if "니다" in compact else "요" if "해요" in compact else "다"}
    else:
        return []
    wrong = tuple(s for s in split_sentences(answer) if (style := _style(s)) and style not in allowed)
    if not wrong:
        return []
    names = "나 ".join(_STYLE_NAMES[style] for style in _STYLE_NAMES if style in allowed)
    message = f"문장 끝이 '{names}'가 아닌 문장이 {len(wrong)}개 있습니다."
    return [AnswerFinding(kind=FindingKind.ENDING, message=message, sentences=wrong)]
