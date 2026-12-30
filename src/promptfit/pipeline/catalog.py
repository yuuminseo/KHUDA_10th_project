"""resources/의 조건 목록, 표현 사전, 템플릿을 읽고 형식을 검사한다."""

import re
from enum import StrEnum
from functools import cache
from importlib.resources import files
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from ..contracts.pipeline import PromptMode, TargetModel


class Impact(StrEnum):
    HIGH = "높음"
    LOW = "낮음"


class _Resource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SlotSpec(_Resource):
    name: str = Field(alias="이름")
    impact: Impact = Field(alias="영향도")
    required: bool = Field(alias="필수", default=False)
    question: str | None = Field(alias="질문", default=None)
    options: tuple[str, ...] = Field(alias="선택지", default=())
    defaults: dict[str, str] = Field(alias="기본값", default_factory=dict)
    guess_unless: re.Pattern[str] | None = Field(alias="추정_제외_패턴", default=None)
    from_document: bool = Field(alias="원문에서_추정", default=False)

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


class QuestionSpec(_Resource):
    """새 글을 쓰기 전에 물을 질문 하나."""

    text: str = Field(alias="질문")
    options: tuple[str, ...] = Field(alias="선택지", default=())
    example: str | None = Field(alias="예시", default=None)
    multiline: bool = Field(alias="길게", default=False)
    required: bool = Field(alias="필수", default=True)
    already: re.Pattern[str] | None = Field(alias="이미_적음", default=None)


class KindSpec(_Resource):
    """글 종류나 상황에 따라 물을 것과 항상 넣을 지침."""

    asks: tuple[str, ...] = Field(alias="묻기")
    changes: dict[str, dict[str, Any]] = Field(alias="바꿔_묻기", default_factory=dict)
    directives: tuple[str, ...] = Field(alias="지침", default=())


class SituationSpec(KindSpec):
    pattern: re.Pattern[str] = Field(alias="패턴")


class Interview(_Resource):
    questions: dict[str, QuestionSpec] = Field(alias="질문")
    kinds: dict[str, KindSpec] = Field(alias="글_종류")
    situations: dict[str, SituationSpec] = Field(alias="상황")
    no_situation: tuple[str, ...] = Field(alias="상황을_보지_않는_글")

    @model_validator(mode="after")
    def _questions_exist(self) -> Self:
        for name, spec in {**self.kinds, **self.situations}.items():
            if missing := ({*spec.asks, *spec.changes} - self.questions.keys()):
                raise ValueError(f"{name}: 질문 목록에 없는 조건입니다: {missing}")
            for slot in spec.changes:
                self.question(slot, spec)
        return self

    def kind(self, document_type: str | None) -> KindSpec:
        return self.kinds[document_type or "*"]

    def situation(self, instruction: str, document_type: str | None) -> SituationSpec | None:
        """지시가 어떤 상황의 글인지. 여러 개면 앞의 것을 고른다. 예: "회의 일정 안내 메일" -> 일정."""
        if document_type in self.no_situation:
            return None
        return next((s for s in self.situations.values() if s.pattern.search(instruction)), None)

    def question(self, slot: str, kind: KindSpec) -> QuestionSpec:
        base = self.questions[slot]
        changes = {**base.model_dump(by_alias=True), **kind.changes.get(slot, {})}
        return QuestionSpec.model_validate(changes)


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


class AmbiguousExpression(_Resource):
    expression: str = Field(alias="표현")
    variants: tuple[str, ...] = Field(alias="변형", default=())
    meanings: tuple[str, ...] = Field(alias="의미_후보", min_length=2)


class ConditionRule(_Resource):
    slot: str = Field(alias="조건")
    pattern: re.Pattern[str] = Field(alias="패턴")
    value: str | None = Field(alias="값", default=None)
    tasks: tuple[str, ...] = Field(alias="작업", default=())


def _read(path: str) -> str:
    return (files("promptfit") / "resources" / path).read_text(encoding="utf-8")


WRITING = "작성"
SUMMARY = "요약"
TOPIC = "주제"
DETAILS = "핵심 내용"
MOOD = "분위기"
LENGTH = "분량"
PROOFREADING = "교정"


@cache
def tasks() -> dict[str, TaskSpec]:
    """작업 유형 목록. 한 지시가 여러 유형에 맞으면 앞의 것을 고른다."""
    names = ("writing", "summary", "tone", "proofreading")
    specs = [TaskSpec.model_validate_json(_read(f"slots/{name}.json")) for name in names]
    return {spec.task_type: spec for spec in specs}


@cache
def interview() -> Interview:
    return Interview.model_validate_json(_read("interview.json"))


@cache
def document_types() -> dict[str, tuple[str, ...]]:
    return TypeAdapter(dict[str, tuple[str, ...]]).validate_json(
        _read("lexicon/document_types.json")
    )


@cache
def ambiguous_expressions() -> dict[str, AmbiguousExpression]:
    items = TypeAdapter(list[AmbiguousExpression]).validate_json(_read("lexicon/ambiguous.json"))
    return {item.expression: item for item in items}


@cache
def directives() -> dict[str, dict[str, str]]:
    return TypeAdapter(dict[str, dict[str, str]]).validate_json(_read("lexicon/directives.json"))


@cache
def condition_rules() -> tuple[ConditionRule, ...]:
    return TypeAdapter(tuple[ConditionRule, ...]).validate_json(_read("lexicon/conditions.json"))


@cache
def refine_guide() -> str:
    return _read("refine.md")


@cache
def judge_guide() -> str:
    return _read("judge.md")


@cache
def template(mode: PromptMode, model: TargetModel) -> str:
    return _read(f"templates/{mode.value}/{model.value}.md")
