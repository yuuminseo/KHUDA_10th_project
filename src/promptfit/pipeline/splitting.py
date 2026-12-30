"""1단계 앞. 한 덩어리로 들어온 프롬프트를 원본 문서와 지시문으로 나눈다.

문서와 지시문은 원문 그대로 잘라내기만 하고 고치지 않는다. 확실하지 않으면 나누지 않는다.
"""

import re

from ..contracts.pipeline import PromptMode, PromptRequest
from .analysis import is_plain_writing, mentions_task, uses_material
from .expressions import find_expressions

_MAX_INSTRUCTION = 300
_MAX_SHORT_INSTRUCTION = 60
_MIN_DOCUMENT = 10
_MIN_DOCUMENT_SAME_LINE = 30  # "내일 내야 합니다. 이 글 다듬어 주세요"의 앞 문장을 문서로 보지 않는다.
_MIN_DOCUMENT_PLAIN_WRITING = 100  # "깔끔하게 써줘"만으로는 앞의 글이 원본인지 조건 설명인지 모른다.

_DOCUMENT_LABEL = r"(?:원본\s*문서|원본\s*글|원본|원문|본문|문서)"
_INSTRUCTION_LABEL = r"(?:지시문|지시\s*사항|지시|요청\s*사항|요청)"
_BLOCK = re.compile(r'^(```|""")[^\n]*\n(.+?)\n\1[ \t]*$', re.MULTILINE | re.DOTALL)
_RULE_LINE = re.compile(r"^[ \t]*(?:-{3,}|={3,}|\*{3,}|_{3,})[ \t]*$", re.MULTILINE)
_SENTENCE = re.compile(r"[^\n]+?(?:[.!?]+(?=\s)|(?=\n)|$)", re.MULTILINE)

_REQUEST_END = re.compile(
    r"(?:줘요?|주세요|주십시오|주시겠어요|줄래요?|주실래요|주라|해라|하세요|하시오|부탁\S*|바랍니다"
    r"|싶어요?|싶습니다|봐|고쳐|다듬기|교정|요약|수정|정리)[\s.!?~:)\]^;ㄱ-ㅎㅏ-ㅣ]*$"
)
_POINTS_TO_TEXT = re.compile(
    r"(?:^|\s)(?:이거|이것|(?:이|위|아래|다음|첨부한?)\s*(?:의\s*)?(?:\S+\s)?"
    r"(?:글|문서|문장|문단|내용|자료|원고|초안|메일|이메일|보고서|리포트|기획서|제안서|논문|에세이|자기소개서|자소서|회의록))"
)
# 문서도 "확인 부탁드립니다."로 끝날 수 있으므로 격식체는 짧은 지시로 보지 않는다.
_FORMAL_END = re.compile(r"(?:니다|부탁\S*)[\s.!?]*$")
_STATEMENT = re.compile(r"(?:다|요|죠|음|함|임)[.!?]+$")


def split_request(request: PromptRequest) -> PromptRequest:
    """문서가 따로 들어오지 않았으면 지시에서 찾아 나눈다."""
    if request.document is not None or request.mode is PromptMode.IMAGE:
        return request
    document, instruction = split_prompt(request.instruction)
    if request.mode is PromptMode.GENERATE and not (document and uses_material(instruction)):
        return request  # 새 글에 넣을 내용을 길게 적은 것이지 고칠 글이 아니다.
    return request.model_copy(update={"document": document, "instruction": instruction})


def split_prompt(text: str) -> tuple[str | None, str]:
    """(원본 문서, 지시문)을 반환한다. 나눌 수 없으면 (None, 전체)."""
    text = text.replace("\r\n", "\n").strip()
    for split in (_by_label, _by_block, _by_request, _by_last_paragraph):
        if found := split(text):
            document, instruction = found
            if len(document) >= _MIN_DOCUMENT and instruction:
                return document, instruction
    return None, text


def _by_label(text: str) -> tuple[str, str] | None:
    """"원문: ... 지시: ..."처럼 이름을 붙인 형태."""
    document = _find_label(_DOCUMENT_LABEL, text)
    if document is None:
        return None
    instruction = _find_label(_INSTRUCTION_LABEL, text)
    if instruction is None:
        return _trim(text[document.end() :]), _trim(text[: document.start()])
    if instruction.start() < document.start():
        return _trim(text[document.end() :]), _trim(text[instruction.end() : document.start()])
    return _trim(text[document.end() : instruction.start()]), _trim(text[instruction.end() :])


def _find_label(name: str, text: str) -> re.Match[str] | None:
    # 문서 안에도 "요청 사항:"이 나올 수 있으므로 문서 이름표는 처음 것, 지시 이름표는 마지막 것을 쓴다.
    found = list(re.finditer(rf"^[ \t]*(?:\[{name}\]|#+\s*{name}[ \t]*$|{name}[ \t]*:)[ \t]*:?", text, re.M))
    if not found:
        return None
    return found[0] if name == _DOCUMENT_LABEL else found[-1]


def _by_block(text: str) -> tuple[str, str] | None:
    """문서를 ``` 나 \"\"\" 로 감싼 형태."""
    blocks = list(_BLOCK.finditer(text))
    if len(blocks) != 1:
        return None
    block = blocks[0]
    return block.group(2).strip(), _trim(text[: block.start()] + "\n" + text[block.end() :])


def _by_request(text: str) -> tuple[str, str] | None:
    """맨 뒤나 맨 앞에서 "이 글 다듬어 줘" 같은 요청을 찾는다. 비슷하면 맨 뒤를 고른다."""
    sentences = [m.span() for m in _SENTENCE.finditer(text) if m.group().strip()]
    candidates = []
    for from_end in (True, False):
        span = _request_span(text, sentences, from_end)
        if span is None:
            continue
        instruction = _trim(text[slice(*span)])
        document = _trim(text[: span[0]] if from_end else text[span[1] :])
        same_line = "\n" not in text[span[0] - 1 : span[1] + 1] if from_end else (
            "\n" not in text[span[1] : span[1] + 1]
        )
        minimum = _MIN_DOCUMENT_SAME_LINE if same_line else _MIN_DOCUMENT
        if is_plain_writing(instruction) and not _POINTS_TO_TEXT.search(instruction):
            if not from_end:  # "보고서 써줘" 뒤의 글은 원본이 아니라 조건 설명일 때가 많다.
                continue
            minimum = _MIN_DOCUMENT_PLAIN_WRITING
        if len(document) >= minimum:
            candidates.append((_score(instruction), document, instruction))
    return max(candidates, key=lambda c: c[0])[1:] if candidates else None


def _by_last_paragraph(text: str) -> tuple[str, str] | None:
    """문서 뒤에 빈 줄을 두고 "다듬어", "말투는 존댓말로"처럼 짧게 쓴 지시를 찾는다."""
    document, _, last = text.rpartition("\n\n")
    last = _trim(last)
    short = len(last) <= _MAX_SHORT_INSTRUCTION and "\n" not in last
    if not short or _STATEMENT.search(last) or _FORMAL_END.search(last) or is_plain_writing(last):
        return None
    if not (_REQUEST_END.search(last) or mentions_task(last)):
        return None
    return _trim(document), last


def _request_span(
    text: str, sentences: list[tuple[int, int]], from_end: bool
) -> tuple[int, int] | None:
    """끝에서부터 문장을 하나씩 더해 요청으로 볼 수 있는 가장 짧은 범위를 찾고, 이어진 요청까지 넓힌다."""
    span = None
    found = False
    for sentence in reversed(sentences) if from_end else sentences:
        part = text[slice(*sentence)].strip()
        if _RULE_LINE.fullmatch(part):
            if span is None:
                continue
            break
        wider = sentence if span is None else (
            (sentence[0], span[1]) if from_end else (span[0], sentence[1])
        )
        if wider[1] - wider[0] > _MAX_INSTRUCTION:
            break
        is_request = _score(part) >= 2
        if not is_request and span is not None:
            other_line = "\n" in text[slice(*wider)]
            if _STATEMENT.search(part) or (found and other_line):
                break
        span = wider
        found = found or _score(text[slice(*span)]) >= 2
        if not found and _STATEMENT.search(part) and not _REQUEST_END.search(part):
            return None
    return span if found else None


def _score(text: str) -> int:
    ends = any(
        _REQUEST_END.search(m.group().strip()) for m in _SENTENCE.finditer(text) if m.group().strip()
    )
    return ends * (1 + mentions_task(text) + bool(_POINTS_TO_TEXT.search(text)) + bool(find_expressions(text)))


def _trim(text: str) -> str:
    """바깥쪽 빈 줄과 구분선만 없앤다."""
    previous = None
    while text != previous:
        previous = text
        text = text.strip()
        first, _, rest = text.partition("\n")
        if _RULE_LINE.fullmatch(first):
            text = rest
        rest, _, last = text.rpartition("\n")
        if _RULE_LINE.fullmatch(last):
            text = rest
    return text
