"""1단계. 입력 분석: 표현 사전과 규칙으로 요청과 원본 문서에서 작업 유형, 조건, 말투를 추출한다."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from ..contracts.pipeline import PromptMode
from . import catalog, image
from .expressions import find_expressions

# "표로 하지 말고"처럼 부정된 조건은 추출하지 않는다.
_NEGATED = re.compile(r"(?:으로|로|를|을)?\s*(?:는|은)?\s*(?:(?:하|쓰|만들|넣|정리하)지\s*(?:말|않|마)|말고|빼고|없이)")
_TOPIC = re.compile(r"([^,.\n]{1,60}?)\s*(?:에\s*대(?:한(?!민국)|해서?|하여)|에\s*관(?:한|해서?|하여)|\s관련)")
_TOPIC_LABEL = re.compile(r"주제(?:는|:)\s*([^,.\n]+)|([^,.\n]{1,60}?)(?:을|를)?\s*주제로")
# 주제 앞에 붙은 다른 조건("교수님께 제출할", "A4 2장으로")을 잘라낸다.
_BEFORE_TOPIC = re.compile(
    r"^.*(?:(?<!함)께|에게|한테|(?:제출|발표|공유|보고|홍보|신청|지원)(?:할|용)"
    r"|(?:과제|숙제|대상|목적)으?로|대상|\S*(?:인|는)데|\d\s*(?:장|쪽|페이지|자)\S*|까지)\s+"
)
_FILLER = re.compile(r"^(?:(?:이번|이|그|좀|그냥|나|내가|저는|혹시)\s+)+")

# 원본 글이 있어도 이런 말과 함께 "써 줘"라고 하면 그 글을 자료로 삼아 새 글을 쓰는 요청이다.
_AS_REFERENCE = re.compile(r"바탕으로|토대로|기반으로|참고|활용해|이용해|(?:자료|내용|글|메모|문서|회의록)으?로\s")
# 어느 지시에나 나오는 말이라 따로 지침으로 만들 필요가 없다.
_ROUTINE = re.compile(
    r"(?:이|위|아래|다음|첨부한)\s*(?:강의\s?자료|강의록|수업|필기|기사|회의록|글|문서|문장|내용|자료|메일|이메일|보고서|기획서|논문|에세이)\S*"
    r"|(?:다듬|고쳐|고치|바꿔|바꾸|교정|수정|정리|요약|작성|써|만들|손봐|부탁|변경|변환|없애|봐)\S*"
    r"|(?:해|하)?\s?(?:줘|주세요|줄래|주실|주시|주라)\S*"
)
_FILLERS = set("조금 이거 이것 이걸 거라 거야 건데 글을 문서 문서를 문장 문장을 보고서 보고서를 메일 메일을 다시 한번 그냥 혹시 있어 전체 전체적으로 전반적으로 그리고 제발".split())
# 앞에서 쓴 글을 이어 가는 요청. 같은 대화에서 정한 주제와 내용을 다시 쓴다.
FOLLOWUP = re.compile(r"다시|이어서|이어\s?써|마저|계속|아까|방금")
_DETAILS = 6  # 조건으로 처리하고 남은 말이 이만큼 있으면 글에 넣을 내용을 적은 것으로 본다.
_TOPIC_HINT = 4
_QUOTE = 90  # 질문에 보여줄 원본 문장의 최대 길이
_TEXT_FOR_IMAGE = re.compile(r"(?:글|문구|설명|대본|캡션|제목)[을를]?\s*(?:\S+\s)?(?:만들|생성|뽑아|지어|추천)")
# "소설처럼 써줘"는 글 종류가 아니라 모호한 표현이고, "일기 예보"는 일기가 아니다.
_NOT_A_TYPE = r"(?!처럼|같이|답게|스럽|\s?예보)"
_REWRITE = re.compile(r"(?:다시|고쳐)\s*써")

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
    interview: dict[str, catalog.QuestionSpec]  # 글 종류나 원본 글을 보고 고른 질문
    quotes: dict[str, str]  # 조건 -> 그 질문을 하게 된 원본 문장


def analyze(
    instruction: str,
    document: str | None = None,
    mode: PromptMode | None = None,
    document_type: str | None = None,
    task: tuple[str, float] | None = None,
) -> Analysis:
    """document_type은 이미 아는 글 종류(LLM의 분류나 템플릿). 없으면 사전으로 찾는다.

    task는 이미 정한 작업 유형과 신뢰도. 없으면 규칙으로 찾는다.
    """
    task_type, task_confidence = task or find_task(instruction, document is not None, mode)
    if task_type == catalog.IMAGE:
        return _analyze_image(instruction, task_confidence)
    document_type = (
        document_type
        or find_document_type(instruction)
        or (find_document_type(_title(document)) if document else None)
    )
    explicit = _find_conditions(instruction, task_type)
    expressions = tuple(dict.fromkeys(f.expression for f in find_expressions(instruction)))
    if task_type == catalog.WRITING:
        interview = _plan_interview(instruction, document_type, explicit, expressions, document)
    else:
        interview = _document_questions(task_type, instruction, document, document_type)
    return Analysis(
        task_type=task_type,
        task_confidence=task_confidence,
        document_type=document_type,
        document_tone=_find_tone(document) if document else None,
        explicit_slots=explicit,
        expressions=expressions,
        interview=interview,
        quotes=_quotes(interview, document or ""),
    )


def _analyze_image(instruction: str, task_confidence: float) -> Analysis:
    kind = image.find_type(instruction)
    explicit = _find_conditions(instruction, catalog.IMAGE)
    if text := image.quoted_text(instruction, kind):
        explicit[image.TEXT] = text
    found = find_expressions(instruction, image=True)
    expressions = tuple(dict.fromkeys(f.expression for f in found))
    followup = bool(FOLLOWUP.search(instruction)) and kind is None
    return Analysis(
        task_type=catalog.IMAGE,
        task_confidence=task_confidence,
        document_type=kind,
        document_tone=None,
        explicit_slots=explicit,
        expressions=expressions,
        interview=image.plan_questions(instruction, kind, explicit, expressions, followup),
        quotes={},
    )


def _document_questions(
    task_type: str, instruction: str, document: str | None, document_type: str | None
) -> dict[str, catalog.QuestionSpec]:
    """AI가 혼자 정할 수 없는 점이 원본 글에 있을 때만 묻는다."""
    return {
        spec.name: question
        for spec in catalog.tasks()[task_type].slots
        if document and (question := spec.document_question)
        and question.fits(instruction, document, document_type)
    }


def _quotes(questions: dict[str, catalog.QuestionSpec], document: str) -> dict[str, str]:
    """질문마다 가장 잘 맞는 원본 문장 하나."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", document) if s.strip()]
    quotes = {}
    for slot, question in questions.items():
        pattern = getattr(question, "document_pattern", None)
        if pattern and sentences:
            best = max(sentences, key=lambda s: (len(pattern.findall(s)), len(s)))
            quotes[slot] = best if len(best) <= _QUOTE else f"{best[:_QUOTE]}…"
    return quotes


def _plan_interview(
    instruction: str,
    document_type: str | None,
    explicit: dict[str, str],
    expressions: tuple[str, ...],
    document: str | None,
) -> dict[str, catalog.QuestionSpec]:
    """글 종류와 상황에 맞는 질문을 고르고, 지시에 이미 적은 것은 뺀다."""
    plan = catalog.interview()
    kind = plan.kind(document_type)
    if FOLLOWUP.search(instruction):  # 앞 글의 조건을 이어 쓰므로 무엇에 대한 글인지만 확인한다.
        topic = catalog.TOPIC
        return {topic: plan.question(topic, kind)} if topic in kind.asks else {}
    situation = plan.situation(instruction, document_type)
    settled = set(explicit)
    words = len(leftover(instruction, catalog.WRITING, catalog.ambiguous_expressions()).split())
    if situation or document is not None or words >= _DETAILS:
        settled.add(catalog.DETAILS)
    if situation or words >= _TOPIC_HINT:
        settled.add(catalog.TOPIC)
    if expressions or "말투" in explicit:
        settled.add(catalog.MOOD)
    asks = dict.fromkeys([*(situation.asks if situation else ()), *kind.asks])
    questions = {slot: plan.question(slot, kind) for slot in asks if slot not in settled}
    return {
        slot: q for slot, q in questions.items() if not (q.already and q.already.search(instruction))
    }


def find_task(
    instruction: str, has_document: bool, mode: PromptMode | None = None
) -> tuple[str, float]:
    """작업 유형과 신뢰도(분명하면 1, 아니면 0.5). 원본 글이 있으면 그 글을 고치는 요청으로 본다."""
    if mode is PromptMode.GENERATE:
        return catalog.WRITING, 1.0
    if mode is PromptMode.REVISE:
        return _find_editing(instruction) or (catalog.PROOFREADING, 0.5)
    if mode is PromptMode.IMAGE:
        return catalog.IMAGE, 1.0
    writes = bool(catalog.tasks()[catalog.WRITING].pattern.search(instruction))
    if not has_document and not writes and _draws(instruction):
        return catalog.IMAGE, 1.0
    if has_document:
        if writes and _is_new_text(instruction):
            return catalog.WRITING, 1.0
        return _find_editing(instruction) or (catalog.PROOFREADING, 0.5)
    if writes:
        return catalog.WRITING, 1.0
    if editing := _find_editing(instruction):
        return editing
    return catalog.WRITING, 1.0 if find_document_type(instruction) else 0.5


def better_mode(instruction: str, mode: PromptMode | None) -> PromptMode | None:
    """고른 기능과 지시가 어긋나면 맞는 기능. 예: "글 생성"을 고르고 "이 글 다듬어 줘"라고 쓴 것."""
    writes = bool(catalog.tasks()[catalog.WRITING].pattern.search(instruction))
    if mode is PromptMode.GENERATE and not writes:
        if _draws(instruction):
            return PromptMode.IMAGE
        if (_find_editing(instruction) or ("", 0))[1] == 1:
            return PromptMode.REVISE
    if mode is PromptMode.REVISE and writes and _is_new_text(instruction):
        return PromptMode.GENERATE
    if mode is PromptMode.IMAGE and writes and find_document_type(instruction) and not _draws(instruction):
        return PromptMode.GENERATE
    return None


def _draws(instruction: str) -> bool:
    """이미지를 만들라는 요청인지. "포스터 문구 만들어 줘"는 글이다."""
    return bool(catalog.tasks()[catalog.IMAGE].pattern.search(instruction)) and not _TEXT_FOR_IMAGE.search(
        instruction
    )


def uses_material(instruction: str) -> bool:
    """앞에 붙인 글을 자료로 삼아 새 글을 쓰라는 요청인지."""
    return bool(_AS_REFERENCE.search(instruction))


def mentions_task(instruction: str) -> bool:
    return _find_editing(instruction) is not None or (
        bool(catalog.tasks()[catalog.WRITING].pattern.search(instruction))
    )


def is_plain_writing(instruction: str) -> bool:
    """다른 글을 고치거나 참고하라는 말 없이 "써 줘"라고만 한 요청."""
    return (
        bool(catalog.tasks()[catalog.WRITING].pattern.search(instruction))
        and _find_editing(instruction) is None
        and not _AS_REFERENCE.search(instruction)
    )


def _is_new_text(instruction: str) -> bool:
    if _REWRITE.search(instruction):
        return False
    names = "|".join(re.escape(w) for words in catalog.document_types().values() for w in words)
    new_document = rf"(?<!이 )(?<!위 )(?<!아래 )(?:{names}|초안)[을를]?\s*(?:하나\s*)?(?:작성|써)"
    return any(re.search(p, instruction) for p in (_AS_REFERENCE, new_document, _TOPIC, _TOPIC_LABEL))


def _find_editing(instruction: str) -> tuple[str, float] | None:
    editing = [t for t in catalog.tasks().values() if t.task_type in catalog.EDITING]
    for task in editing:
        if task.pattern.search(instruction):
            return task.task_type, 1.0
    for task in editing:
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


def clean_topic(text: str) -> str:
    return _FILLER.sub("", _BEFORE_TOPIC.sub("", text.strip())).strip()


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
    if "주제" not in names:
        return slots
    if match := _TOPIC_LABEL.search(instruction) or _TOPIC.search(instruction):
        if topic := clean_topic(next(filter(None, match.groups()))):
            slots["주제"] = topic
    return slots


def _find_tone(document: str) -> str | None:
    counts = {tone: len(pattern.findall(document)) for tone, pattern in _TONES.items()}
    tone = max(counts, key=counts.__getitem__)
    return tone if counts[tone] else None
