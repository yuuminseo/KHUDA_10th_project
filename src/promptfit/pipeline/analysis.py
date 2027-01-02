"""1단계. 입력 분석: 표현 사전과 규칙으로 지시문과 원본 문서에서 작업 유형, 조건, 말투를 추출한다."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from . import catalog
from .expressions import find_expressions

# "표로 하지 말고"처럼 부정된 조건은 추출하지 않는다.
_NEGATED = re.compile(r"(?:으로|로|를|을)?\s*(?:는|은)?\s*(?:(?:하|쓰|만들|넣|정리하)지\s*(?:말|않|마)|말고|빼고|없이)")
# 어느 지시에나 나오는 말이라 따로 지침으로 만들 필요가 없다.
_ROUTINE = re.compile(
    r"(?:이|위|아래|다음|첨부한)\s*(?:강의\s?자료|강의록|수업|필기|기사|회의록|글|문서|문장|내용|자료|메일|이메일|보고서|기획서|논문|에세이)\S*"
    r"|(?:다듬|고쳐|고치|바꿔|바꾸|교정|수정|정리|요약|작성|써|만들|손봐|부탁|변경|변환|없애|봐)\S*"
    r"|(?:해|하)?\s?(?:줘|주세요|줄래|주실|주시|주라)\S*"
)
_FILLERS = set("조금 이거 이것 이걸 거라 거야 건데 글을 문서 문서를 문장 문장을 보고서 보고서를 메일 메일을 다시 한번 그냥 혹시 있어 전체 전체적으로 전반적으로 그리고 제발".split())
# 앞에서 고친 글을 이어 가는 요청. 같은 대화에서 정한 조건을 다시 쓴다.
FOLLOWUP = re.compile(r"다시|이어서|이어\s?써|마저|계속|아까|방금")
_QUOTE = 90  # 질문에 보여줄 원본 문장의 최대 길이
# "소설처럼 써줘"는 글 종류가 아니라 모호한 표현이고, "일기 예보"는 일기가 아니다.
_NOT_A_TYPE = r"(?!처럼|같이|답게|스럽|\s?예보)"

_TONES = {
    "~습니다 체": re.compile(r"니다[.!?]"),
    "~해요 체": re.compile(r"요[.!?]"),
    "~다 체": re.compile(r"(?<!니)다[.!?]"),
}


@dataclass(frozen=True)
class Analysis:
    task_type: str
    task_confidence: float
    document_type: str | None
    document_tone: str | None
    explicit_slots: dict[str, str]
    expressions: tuple[str, ...]
    interview: dict[str, catalog.DocumentQuestion]  # 원본 글과 지시를 보고 고른 질문
    quotes: dict[str, str]  # 조건 -> 그 질문을 하게 된 원본 문장


def analyze(
    instruction: str,
    document: str | None = None,
    document_type: str | None = None,
    task: tuple[str, float] | None = None,
) -> Analysis:
    """document_type은 이미 아는 글 종류(LLM의 분류나 템플릿). 없으면 사전으로 찾는다.

    task는 이미 정한 작업 유형과 신뢰도. 없으면 규칙으로 찾는다.
    """
    task_type, task_confidence = task or find_task(instruction)
    document_type = (
        document_type
        or find_document_type(instruction)
        or (find_document_type(_title(document)) if document else None)
    )
    interview = _document_questions(task_type, instruction, document, document_type)
    return Analysis(
        task_type=task_type,
        task_confidence=task_confidence,
        document_type=document_type,
        document_tone=_find_tone(document) if document else None,
        explicit_slots=_find_conditions(instruction, task_type),
        expressions=tuple(dict.fromkeys(f.expression for f in find_expressions(instruction))),
        interview=interview,
        quotes=_quotes(interview, document or ""),
    )


def _document_questions(
    task_type: str, instruction: str, document: str | None, document_type: str | None
) -> dict[str, catalog.DocumentQuestion]:
    """AI가 혼자 정할 수 없는 점이 원본 글에 있을 때만 묻는다."""
    return {
        spec.name: question
        for spec in catalog.tasks()[task_type].slots
        if document and (question := spec.document_question)
        and question.fits(instruction, document, document_type)
    }


def _quotes(questions: dict[str, catalog.DocumentQuestion], document: str) -> dict[str, str]:
    """질문마다 가장 잘 맞는 원본 문장 하나."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", document) if s.strip()]
    quotes = {}
    for slot, question in questions.items():
        pattern = question.document_pattern
        if pattern and sentences:
            best = max(sentences, key=lambda s: (len(pattern.findall(s)), len(s)))
            quotes[slot] = best if len(best) <= _QUOTE else f"{best[:_QUOTE]}…"
    return quotes


def find_task(instruction: str) -> tuple[str, float]:
    """작업 유형과 신뢰도(분명하면 1, 아니면 0.5). 단서가 없으면 교정으로 본다."""
    return _find_editing(instruction) or (catalog.PROOFREADING, 0.5)


def mentions_task(instruction: str) -> bool:
    return _find_editing(instruction) is not None


def _find_editing(instruction: str) -> tuple[str, float] | None:
    tasks = catalog.tasks().values()
    for task in tasks:
        if task.pattern.search(instruction):
            return task.task_type, 1.0
    for task in tasks:
        if task.unsure_pattern and task.unsure_pattern.search(instruction):
            return task.task_type, 0.5
    return None


def leftover(instruction: str, task_type: str, known: Iterable[str]) -> str:
    """조건 규칙과 뜻이 정해진 표현(known)으로 처리한 말을 빼고 남은 말. 없으면 빈 문자열."""
    known = set(known)
    spans = [(f.start, f.end) for f in find_expressions(instruction) if f.expression in known]
    names = catalog.tasks()[task_type].slot_names
    for rule in catalog.condition_rules():
        if rule.slot in names and (not rule.tasks or task_type in rule.tasks):
            spans += [m.span() for m in rule.pattern.finditer(instruction)]
    chars = list(instruction)
    for start, end in spans:
        # 조사와 어미까지 함께 지운다. 예: "맞춤법"만, "3줄"로
        while end < len(chars) and "가" <= instruction[end] <= "힣":
            end += 1
        chars[start:end] = " " * (end - start)
    words = re.findall(r"[가-힣A-Za-z0-9]+", _ROUTINE.sub(" ", "".join(chars)))
    return " ".join(word for word in words if len(word) > 1 and word not in _FILLERS)


def _title(document: str) -> str:
    """첫 줄이 제목처럼 짧으면 제목으로 본다."""
    first = document.strip().partition("\n")[0].strip()
    return first if len(first) <= 40 and not re.search(r"[.!?,]$", first) else ""


def find_document_type(instruction: str) -> str | None:
    """가장 뒤에 나온 문서 이름을 고른다. 예: "논문을 바탕으로 보고서 써줘" -> 보고서."""
    found = [
        (match.start(), name)
        for name, words in catalog.document_types().items()
        for word in words
        for match in re.finditer(re.escape(word) + _NOT_A_TYPE, instruction)
    ]
    return max(found)[1] if found else None


def _find_conditions(instruction: str, task_type: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    names = catalog.tasks()[task_type].slot_names
    for rule in catalog.condition_rules():
        if rule.slot in slots or rule.slot not in names:
            continue
        if rule.tasks and task_type not in rule.tasks:
            continue
        for match in rule.pattern.finditer(instruction):
            if _NEGATED.match(instruction, match.end()):
                continue
            value = rule.value or (match.group(1) if rule.pattern.groups else match.group())
            if value.strip():
                slots[rule.slot] = value.strip()
                break
    return slots


def _find_tone(document: str) -> str | None:
    counts = {tone: len(pattern.findall(document)) for tone, pattern in _TONES.items()}
    tone = max(counts, key=counts.__getitem__)
    return tone if counts[tone] else None
