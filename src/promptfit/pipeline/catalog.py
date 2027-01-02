"""resources/의 조건 목록, 표현 사전, 템플릿을 읽고 형식을 검사한다."""

import re
from enum import StrEnum
from functools import cache
from importlib.resources import files
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from ..contracts.pipeline import TargetModel


class Impact(StrEnum):
    HIGH = "높음"
    LOW = "낮음"


class _Resource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DocumentQuestion(_Resource):
    """원본 글이나 지시에 이런 말이 있을 때만 묻는 질문. 예: 개인 경험이 섞인 보고서."""

    text: str = Field(alias="질문")
    options: tuple[str, ...] = Field(alias="선택지", default=())
    example: str | None = Field(alias="예시", default=None)
    multiline: bool = Field(alias="길게", default=False)
    required: bool = Field(alias="필수", default=False)
    already: re.Pattern[str] | None = Field(alias="이미_적음", default=None)
    document_pattern: re.Pattern[str] | None = Field(alias="원문_패턴", default=None)
    minimum: int = Field(alias="최소_횟수", default=1)
    instruction_pattern: re.Pattern[str] | None = Field(alias="지시_패턴", default=None)
    document_types: tuple[str, ...] = Field(alias="묻는_글", default=())
    replaces: tuple[str, ...] = Field(alias="대신하는_선택지", default=())

    def fits(self, instruction: str, document: str, document_type: str | None) -> bool:
        if self.document_types and (document_type or "*") not in self.document_types:
            return False
        if self.already and self.already.search(instruction):
            return False
        if self.instruction_pattern and not self.instruction_pattern.search(instruction):
            return False
        pattern = self.document_pattern
        return pattern is None or len(pattern.findall(document)) >= self.minimum


class SlotSpec(_Resource):
    name: str = Field(alias="이름")
    impact: Impact = Field(alias="영향도")
    required: bool = Field(alias="필수", default=False)
    question: str | None = Field(alias="질문", default=None)
    options: tuple[str, ...] = Field(alias="선택지", default=())
    defaults: dict[str, str] = Field(alias="기본값", default_factory=dict)
    guess_unless: re.Pattern[str] | None = Field(alias="추정_제외_패턴", default=None)
    from_document: bool = Field(alias="원문에서_추정", default=False)
    final_options: tuple[str, ...] = Field(alias="끝내는_선택지", default=())
    document_question: DocumentQuestion | None = Field(alias="원문_질문", default=None)

    @model_validator(mode="after")
    def _high_impact_needs_question(self) -> Self:
        if self.impact is Impact.HIGH and self.question is None:
            raise ValueError(f"영향도가 높은 조건에는 질문이 필요합니다: {self.name}")
        return self

    def default_for(self, document_type: str | None) -> str | None:
        return self.defaults.get(document_type or "*", self.defaults.get("*"))


class Example(_Resource):
    """조건이 이 값으로 정해졌을 때만 보여주는 예시."""

    slot: str = Field(alias="조건")
    value: str = Field(alias="값")
    source: str = Field(alias="원문")
    result: str = Field(alias="결과")


class TaskSpec(_Resource):
    task_type: str = Field(alias="작업_유형")
    pattern: re.Pattern[str] = Field(alias="구분_패턴")
    unsure_pattern: re.Pattern[str] | None = Field(alias="애매한_패턴", default=None)
    role: str = Field(alias="역할")
    instruction: str = Field(alias="작업_지시")
    principles: tuple[str, ...] = Field(alias="원칙")
    slots: tuple[SlotSpec, ...] = Field(alias="조건")
    examples: tuple[Example, ...] = Field(alias="예시", default=())

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.slots)


class StyleRule(_Resource):
    text: str = Field(alias="문장")
    only: tuple[str, ...] = Field(alias="넣는_글", default=())
    excluded: tuple[str, ...] = Field(alias="빼는_글", default=())
    unless: re.Pattern[str] | None = Field(alias="빼는_때", default=None)


class StyleSample(_Resource):
    kinds: tuple[str, ...] = Field(alias="글")
    stiff: str = Field(alias="딱딱함")
    natural: str = Field(alias="자연스러움")
    unless: re.Pattern[str] | None = Field(alias="빼는_때", default=None)


class Style(_Resource):
    unless: re.Pattern[str] = Field(alias="쓰지_않는_때")
    rules: tuple[StyleRule, ...] = Field(alias="기준")
    samples: tuple[StyleSample, ...] = Field(alias="보기")


class AmbiguousExpression(_Resource):
    expression: str = Field(alias="표현")
    variants: tuple[str, ...] = Field(alias="변형", default=())
    meanings: tuple[str, ...] = Field(alias="의미_후보", min_length=2)
    form: bool = Field(alias="형식", default=False)  # 글의 양식을 말하는 표현. 글 종류를 알면 양식 후보를 더한다.


class MeaningSlot(_Resource):
    """뜻이 조건의 값 하나와 같다. 예: 해요체로 -> 말투 "~해요 체", 번역투를 고쳐서 -> 중점 사항 "번역투"."""

    slot: str = Field(alias="조건")
    value: str = Field(alias="값")


class ConditionRule(_Resource):
    slot: str = Field(alias="조건")
    pattern: re.Pattern[str] = Field(alias="패턴")
    value: str | None = Field(alias="값", default=None)
    tasks: tuple[str, ...] = Field(alias="작업", default=())


def _read(path: str) -> str:
    return (files("promptfit") / "resources" / path).read_text(encoding="utf-8")


PROOFREADING = "교정"
SUMMARY = "요약"
TONE = "어조 변환"
DETAILS = "핵심 내용"
EDITING = (PROOFREADING, SUMMARY, TONE)  # 작업 유형 전체. 모두 원본 글을 고친다.


@cache
def tasks() -> dict[str, TaskSpec]:
    """작업 유형 목록. 한 지시가 여러 유형에 맞으면 앞의 것을 고른다."""
    names = ("summary", "tone", "proofreading")
    specs = [TaskSpec.model_validate_json(_read(f"slots/{name}.json")) for name in names]
    return {spec.task_type: spec for spec in specs}


@cache
def style() -> Style:
    return Style.model_validate_json(_read("style.json"))


@cache
def document_types() -> dict[str, tuple[str, ...]]:
    return TypeAdapter(dict[str, tuple[str, ...]]).validate_json(
        _read("lexicon/document_types.json")
    )


@cache
def ambiguous_expressions() -> dict[str, AmbiguousExpression]:
    items = TypeAdapter(list[AmbiguousExpression]).validate_json(_read("lexicon/ambiguous.json"))
    return {item.expression: item for item in items}


GENERIC_FORM = "글 종류의 기본 양식대로"  # 글 종류를 알면 document_forms()의 후보로 바꾼다.


@cache
def document_forms() -> dict[str, tuple[str, ...]]:
    """글 종류 -> 그 글의 양식을 따르라는 선택지. 지침은 directives()["표현"]에 있다."""
    return TypeAdapter(dict[str, tuple[str, ...]]).validate_json(_read("lexicon/document_forms.json"))


@cache
def meaning_slots() -> dict[str, MeaningSlot]:
    """뜻 -> 같은 값을 가진 조건. 지금은 표시만 하고 조건을 채우지 않는다."""
    return TypeAdapter(dict[str, MeaningSlot]).validate_json(_read("lexicon/meaning_slots.json"))


def expression_options(expression: str, document_type: str | None = None) -> tuple[str, ...]:
    """모호한 표현의 선택지. 양식에 관한 표현이고 글 종류를 알면 그 글의 양식 후보를 붙인다."""
    known = ambiguous_expressions().get(expression)
    if known is None:
        return ()
    forms = document_forms().get(document_type or "", ()) if known.form else ()
    if not forms:
        return known.meanings
    if GENERIC_FORM in known.meanings:
        at = known.meanings.index(GENERIC_FORM)
        return (*known.meanings[:at], *forms, *known.meanings[at + 1 :])
    return (*known.meanings, *forms)


@cache
def directives() -> dict[str, dict[str, str]]:
    return TypeAdapter(dict[str, dict[str, str]]).validate_json(_read("lexicon/directives.json"))


@cache
def condition_rules() -> tuple[ConditionRule, ...]:
    return TypeAdapter(tuple[ConditionRule, ...]).validate_json(_read("lexicon/conditions.json"))


@cache
def guide(name: str) -> str:
    """LLM에 보내는 설명. 예: refine -> resources/refine.md"""
    return _read(f"{name}.md")


@cache
def template(model: TargetModel) -> str:
    return _read(f"templates/{model.value}.md")
