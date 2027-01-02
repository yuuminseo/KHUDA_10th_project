"""규칙 기반 판단기. 학습 모델이 없거나 품질 기준에 미달할 때 사용한다."""

import re

from ...contracts.memory import RetrievedMemory
from ...contracts.pipeline import (
    Evidence,
    EvidenceSource,
    IntentInput,
    IntentPrediction,
    PromptMode,
    SlotPrediction,
    expression_slot,
)
from .. import catalog, image
from ..analysis import FOLLOWUP, clean_topic, find_task
from ..catalog import SlotSpec
from ..expressions import find_expressions

EXPLICIT = 1.0
CHOSEN = 0.95  # 사용자가 고른 템플릿의 값
GUESSED = 0.7  # 문장 구조나 원본 글의 말투로 짐작한 값
UNSURE = 0.5  # 사용자가 확인하지 않았거나 서로 충돌하는 메모리

# 문서 이름 앞의 말이 이런 단어뿐이면 주제로 보지 않는다. 예: "이번 과제 보고서"
_NOT_TOPIC = set("이 그 이번 과제 숙제 연구 실험 주간 월간 사업 최종 중간 짧은 긴 새 새로운 좀 학교 회사 업무".split())
# 주제는 명사구이므로 이런 말이 나오면 그 뒤부터 본다. 예: "블로그에 올릴 제주도 여행" -> 제주도 여행
_NOT_NOUN = re.compile(
    r"(?:는|은|쓴|때|에|께|한테|에게|까지|해서|하고|으로|바탕|(?<!역)할|쓸|낼|릴|드릴|\S{2}로|대상)$"
)
# 앞의 꾸미는 말이 없으면 무엇인지 알 수 없는 말. 예: "자리를 못 잡은 날 이야기"의 "날 이야기"
_NEEDS_CLAUSE = set("날 때 일 것 점 순간 하루 이유 이야기 얘기 경험 기억 추억 과정".split())


class RuleJudge:
    def predict(self, intent_input: IntentInput) -> IntentPrediction:
        if intent_input.template:
            # 템플릿에서 정한 뜻은 이번 요청에 그 말이 없어도 조건으로 쓴다.
            prefix = expression_slot("")
            saved = [s.removeprefix(prefix) for s in intent_input.template.conditions if s.startswith(prefix)]
            merged = tuple(dict.fromkeys([*intent_input.expressions, *saved]))
            intent_input = intent_input.model_copy(update={"expressions": merged})
        if intent_input.task_type:
            task_type, confidence = intent_input.task_type, intent_input.task_confidence
        else:
            task_type, confidence = find_task(
                intent_input.instruction, intent_input.has_document, intent_input.mode
            )
        if task_type == catalog.IMAGE:
            return IntentPrediction(
                task_type=task_type,
                task_confidence=confidence,
                slots=(
                    *(_expression_meaning(e, intent_input, True) for e in intent_input.expressions),
                    *(_image_value(spec.name, intent_input) for spec in catalog.tasks()[task_type].slots),
                ),
            )
        return IntentPrediction(
            task_type=task_type,
            task_confidence=confidence,
            slots=(
                *(_expression_meaning(e, intent_input) for e in intent_input.expressions),
                *(_slot_value(spec, intent_input) for spec in catalog.tasks()[task_type].slots),
                *(_fact(slot, intent_input) for slot in _facts(task_type, intent_input)),
            ),
        )


def _expression_meaning(
    expression: str, intent_input: IntentInput, for_image: bool = False
) -> SlotPrediction:
    """글에서 정한 "깔끔하게"의 뜻을 그림에 쓰거나, 그림에서 정한 뜻을 글에 쓰지 않는다."""
    memories = [
        m
        for m in intent_input.relevant_memory
        if m.item.expression == expression and (m.item.task_type == catalog.IMAGE) == for_image
    ]
    slot = expression_slot(expression)
    return _from_template(slot, intent_input) or _from_memory(slot, memories) or _unknown(slot)


def _image_value(slot: str, intent_input: IntentInput) -> SlotPrediction:
    if value := intent_input.explicit_slots.get(slot):
        return _predict(slot, value, EXPLICIT, Evidence(source=EvidenceSource.REQUEST, text=value))
    if prediction := _from_template(slot, intent_input):
        return prediction
    # 그릴 내용은 그림마다 다르므로, 같은 대화에서도 그림체나 비율만 다시 쓴다.
    asks = catalog.image_interview().kind(intent_input.document_type).asks
    if slot not in image.LOOK or slot not in asks:
        return _unknown(slot)
    memories = [m for m in intent_input.relevant_memory if m.item.slot == slot and not m.item.expression]
    return _reuse(slot, memories, intent_input, per_document=True) or _unknown(slot)


def _facts(task_type: str, intent_input: IntentInput) -> list[str]:
    """날짜, 장소처럼 조건 목록에는 없고 새 글을 쓸 때만 묻는 것."""
    if task_type != catalog.WRITING:
        return []
    plan = catalog.interview()
    names = catalog.tasks()[task_type].slot_names
    situation = plan.situation(intent_input.instruction, intent_input.document_type)
    asks = [*(situation.asks if situation else ()), *plan.kind(intent_input.document_type).asks]
    return [slot for slot in dict.fromkeys(asks) if slot not in names]


def _fact(slot: str, intent_input: IntentInput) -> SlotPrediction:
    memories = [m for m in intent_input.relevant_memory if m.item.slot == slot]
    return _reuse(slot, memories, intent_input) or _unknown(slot)


def _reuse(
    slot: str,
    memories: list[RetrievedMemory],
    intent_input: IntentInput,
    per_document: bool = False,
) -> SlotPrediction | None:
    """이어 쓰는 요청이 아니면, 앞 글에서 정한 값을 그대로 쓰지 않고 후보로만 보여준다."""
    prediction = _from_memory(slot, memories)
    if prediction is None or FOLLOWUP.search(intent_input.instruction):
        return prediction
    if intent_input.mode is not PromptMode.GENERATE and not per_document:
        return prediction
    return prediction.model_copy(update={"confidence": min(prediction.confidence, UNSURE)})


def _slot_value(spec: SlotSpec, intent_input: IntentInput) -> SlotPrediction:
    slot = spec.name
    # 현재 요청에서 명시한 조건이 메모리보다 항상 우선한다.
    if value := intent_input.explicit_slots.get(slot):
        return _predict(slot, value, EXPLICIT, Evidence(source=EvidenceSource.REQUEST, text=value))
    if prediction := _from_template(slot, intent_input):
        return prediction
    asks_topic = catalog.TOPIC in catalog.interview().kind(intent_input.document_type).asks
    if slot == catalog.TOPIC and asks_topic and (topic := _guess_topic(intent_input)):
        return _predict(slot, topic, GUESSED, Evidence(source=EvidenceSource.REQUEST, text=topic))
    memories = [
        m for m in intent_input.relevant_memory if m.item.slot == slot and not m.item.expression
    ]
    if slot in (catalog.TOPIC, catalog.DETAILS) and not FOLLOWUP.search(intent_input.instruction):
        memories = []  # 같은 대화라도 새 글에 앞 글의 내용을 넣지 않는다.
    per_document = spec.document_question is not None  # 글마다 다시 정할 조건
    if prediction := _reuse(slot, memories, intent_input, per_document):
        return prediction
    if slot == "말투" and spec.from_document and (tone := intent_input.document_tone):
        return _predict(slot, tone, GUESSED, Evidence(source=EvidenceSource.DOCUMENT, text=tone))
    return _unknown(slot)


def _from_template(slot: str, intent_input: IntentInput) -> SlotPrediction | None:
    template = intent_input.template
    if template is None or not (value := template.conditions.get(slot)):
        return None
    evidence = Evidence(
        source=EvidenceSource.MEMORY, text=f"{template.keyword} 템플릿", memory_id=template.id
    )
    return _predict(slot, value, CHOSEN, evidence)


def _from_memory(slot: str, memories: list[RetrievedMemory]) -> SlotPrediction | None:
    if not memories:
        return None
    # 확인된 메모리를 먼저 보고, 그 안에서는 메모리 파트가 정한 관련도 순서를 따른다.
    best = max(memories, key=lambda m: (m.item.user_confirmed, m.relevance))
    conflict = any(
        m.item.value != best.item.value
        and m.item.user_confirmed
        and m.relevance >= best.relevance
        for m in memories
    )
    confidence = best.relevance
    if conflict or not best.item.user_confirmed:
        confidence = min(confidence, UNSURE)
    evidence = Evidence(
        source=EvidenceSource.MEMORY, text=best.item.source_text, memory_id=best.item.id
    )
    return _predict(slot, best.item.value, confidence, evidence)


def _guess_topic(intent_input: IntentInput) -> str | None:
    """문서 이름이나 "글" 바로 앞의 말을 주제로 짐작한다. 예: "기후 변화 보고서 써줘" -> 기후 변화."""
    if intent_input.document_type is None:
        names = r"\s글(?=\s|을|$)"
    else:
        words = catalog.document_types()[intent_input.document_type]
        names = "|".join(map(re.escape, words))
    instruction = intent_input.instruction
    for vague in find_expressions(instruction):
        blank = " " * (vague.end - vague.start)
        instruction = instruction[: vague.start] + blank + instruction[vague.end :]
    found = list(re.finditer(names, instruction))
    if not found:
        return None
    before = re.split(r"[,.\n]", instruction[: found[-1].start()])[-1]
    topic = clean_topic(before + " ")
    words = _without_object_particle(topic.strip()).split()
    for index in range(len(words) - 1, -1, -1):
        if _NOT_NOUN.search(words[index]):
            rest = words[index + 1 :]
            if index and rest and rest[0] in _NEEDS_CLAUSE and words[index].endswith(("은", "는")):
                break
            words = rest
            break
    if all(word in _NOT_TOPIC | _NEEDS_CLAUSE for word in words):
        return None
    return " ".join(words)


def _without_object_particle(topic: str) -> str:
    """"제주도 여행을 블로그 글로"의 "을"을 뗀다. "가을", "마을"처럼 받침 뒤가 아닌 "을"은 낱말의 일부다."""
    if len(topic) < 2 or topic[-1] not in "을를":
        return topic
    has_final = "가" <= topic[-2] <= "힣" and (ord(topic[-2]) - ord("가")) % 28 != 0
    return topic[:-1] if has_final == (topic[-1] == "을") else topic


def _predict(slot: str, value: str, confidence: float, evidence: Evidence) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=value, confidence=confidence, evidence=(evidence,))


def _unknown(slot: str) -> SlotPrediction:
    return SlotPrediction(slot=slot, value=None, confidence=0)
