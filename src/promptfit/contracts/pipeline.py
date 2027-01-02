"""파이프라인 입출력 형식: 요청, 템플릿 선택, 슬롯 판단(값, 신뢰도, 근거, 행동), 질문, 최종 결과.

작업 유형과 슬롯 이름은 문자열이며, 목록은 resources/slots에서 관리한다.
모호한 표현의 뜻은 표현마다 `표현:깔끔하게` 같은 슬롯 하나로 다룬다(expression_slot).
"""

from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, model_validator

from ._base import Contract, NonEmptyStr, Score
from .memory import RetrievedMemory, SavedTemplate


def expression_slot(expression: str) -> str:
    """모호한 표현의 뜻을 담는 슬롯 이름."""
    return f"표현:{expression}"


class TargetModel(StrEnum):
    GPT = "gpt"
    CLAUDE = "claude"
    GEMINI = "gemini"


class PromptMode(StrEnum):
    GENERATE = "generate"  # 지시문만으로 새 글을 쓴다. 원본 글은 자료로만 쓴다.
    REVISE = "revise"  # 원본 글을 고친다.
    IMAGE = "image"  # 이미지를 새로 만들거나 고친다.


class PromptRequest(Contract):
    """파이프라인 입력."""

    user_id: NonEmptyStr
    instruction: NonEmptyStr = Field(
        description="사용자가 쓴 프롬프트 원문. document가 없으면 파이프라인이 여기서 원본 글과"
        " 지시문을 나누고, 결과의 request에는 나눈 값을 담는다."
    )
    target_model: TargetModel
    document: NonEmptyStr | None = Field(default=None, description="고치거나 참고할 원본 글")
    mode: PromptMode | None = Field(
        default=None, description="사용자가 고른 기능. None이면 지시문을 보고 정한다."
    )
    task_type: NonEmptyStr | None = Field(
        default=None, description="사용자가 확인 화면에서 고른 작업 유형(교정, 요약, 어조 변환)"
    )
    conversation_id: NonEmptyStr | None = None
    use_memory: bool = Field(
        default=True, description="False면 메모리를 검색하거나 저장하지 않는다. 평가의 비교 방식에도 쓴다."
    )


# --- 2~3단계: 의도 판단 모델의 입력과 출력 (학습 데이터도 같은 형식을 쓴다) ---


class IntentInput(Contract):
    instruction: NonEmptyStr
    has_document: bool = Field(default=False, description="고치거나 참고할 원본 글이 있는지")
    mode: PromptMode | None = Field(default=None, description="사용자가 고른 기능")
    task_type: NonEmptyStr | None = Field(
        default=None, description="먼저 정한 작업 유형. None이면 판단기가 정한다."
    )
    task_confidence: Score = 1
    document_type: NonEmptyStr | None = None
    document_tone: NonEmptyStr | None = None
    explicit_slots: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict, description="1단계 규칙이 요청에서 분명하게 찾은 조건"
    )
    expressions: tuple[NonEmptyStr, ...] = Field(
        default=(), description="지시에서 찾은 모호한 표현(표현 사전의 대표형)"
    )
    relevant_memory: tuple[RetrievedMemory, ...] = ()
    askable: tuple[NonEmptyStr, ...] = Field(
        default=(), description="글 종류와 상황에 맞아 이번에 물을 수 있는 조건"
    )
    template: SavedTemplate | None = Field(
        default=None, description="사용자가 고른 템플릿. 요청에 적은 조건 다음으로 우선한다."
    )


class EvidenceSource(StrEnum):
    REQUEST = "request"  # 현재 지시
    DOCUMENT = "document"  # 원본 글
    MEMORY = "memory"  # 사용자 메모리나 사용자가 고른 템플릿
    LLM = "llm"  # 지시문을 읽은 LLM의 짐작
    DEFAULT = "default"  # 안전한 기본값
    USER_ANSWER = "user_answer"  # 확인 질문에 대한 답변


class Evidence(Contract):
    """값을 그렇게 판단한 근거. 확인 화면에 출처로 표시한다."""

    source: EvidenceSource
    text: NonEmptyStr | None = Field(default=None, description="근거가 된 원문이나 설명")
    memory_id: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _memory_id_matches_source(self) -> Self:
        if (self.source is EvidenceSource.MEMORY) != (self.memory_id is not None):
            raise ValueError("memory_id는 source가 memory일 때만, 그리고 반드시 있어야 합니다")
        return self


class SlotPrediction(Contract):
    slot: NonEmptyStr
    value: NonEmptyStr | None = Field(description="None이면 값을 판단하지 못한 것")
    confidence: Score
    evidence: tuple[Evidence, ...] = ()


class IntentPrediction(Contract):
    task_type: NonEmptyStr
    task_confidence: Score
    slots: tuple[SlotPrediction, ...]


# --- 4단계: 행동 결정과 질문 ---


class Action(StrEnum):
    CONFIRM = "confirm"  # 요청, 원본 글, 사용자 답변에서 확인된 값
    INFER = "infer"  # 메모리, 기본값, LLM 등으로 추론한 값
    ASK = "ask"  # 사용자에게 질문할 조건


CONFIRMABLE = {EvidenceSource.REQUEST, EvidenceSource.DOCUMENT, EvidenceSource.USER_ANSWER}


class SlotDecision(Contract):
    slot: NonEmptyStr
    action: Action
    value: NonEmptyStr | None = None
    confidence: Score
    evidence: tuple[Evidence, ...] = ()
    reason: NonEmptyStr | None = Field(default=None, description="예: 근거 부족, 오판 영향 높음")

    @model_validator(mode="after")
    def _action_matches_value(self) -> Self:
        if self.action is Action.ASK:
            if self.value is not None:
                raise ValueError("ask인 슬롯에는 값을 넣을 수 없습니다")
            return self
        if self.value is None or not self.evidence:
            raise ValueError("confirm과 infer에는 값과 근거가 필요합니다")
        if self.action is Action.CONFIRM and not any(
            e.source in CONFIRMABLE for e in self.evidence
        ):
            raise ValueError("메모리나 기본값만으로는 confirm할 수 없습니다")
        return self


class Question(Contract):
    """조건 하나를 묻는 질문."""

    slot: NonEmptyStr
    text: NonEmptyStr
    options: tuple[NonEmptyStr, ...] = Field(
        default=(), description="비어 있으면 주제처럼 직접 입력받는 질문"
    )
    example: NonEmptyStr | None = Field(default=None, description="입력칸에 보여줄 답변 예시")
    multiline: bool = Field(default=False, description="여러 줄로 적는 질문인지")
    quote: NonEmptyStr | None = Field(default=None, description="이 질문을 하게 된 원본 문장")
    final_options: tuple[NonEmptyStr, ...] = Field(
        default=(), description="고르면 나머지 질문이 필요 없는 선택지. 예: 맞춤법만"
    )
    expression: NonEmptyStr | None = Field(
        default=None, description="뜻을 묻는 모호한 표현. 답변을 사용자 습관으로 저장할 때 쓴다."
    )


class Answer(Contract):
    slot: NonEmptyStr
    value: NonEmptyStr = Field(description="고른 선택지. 직접 입력한 값도 허용한다.")


# --- 5~6단계: 결과 ---


class ValidationIssue(Contract):
    message: NonEmptyStr
    slot: NonEmptyStr | None = None


class _ResultBase(Contract):
    request: PromptRequest
    task_type: NonEmptyStr
    task_confidence: Score = Field(description="낮으면 확인 화면에서 유형을 고르게 한다.")
    document_type: NonEmptyStr | None = Field(
        default=None, description="글이나 이미지의 종류. 예: 보고서. 이어서 처리할 때 다시 분류하지 않는다."
    )
    decisions: tuple[SlotDecision, ...]
    unresolved_slots: tuple[NonEmptyStr, ...] = Field(
        default=(), description="값을 모르지만 질문하지도 않은 조건. 확인 화면에 빈칸으로 표시한다."
    )

    @model_validator(mode="after")
    def _slots_are_unique(self) -> Self:
        slots = [d.slot for d in self.decisions] + list(self.unresolved_slots)
        if len(slots) != len(set(slots)):
            raise ValueError("같은 슬롯이 두 번 이상 들어 있습니다")
        return self


class NeedsTemplate(Contract):
    """저장해 둔 템플릿을 쓸지 고르게 하려고 멈춘 상태. Pipeline.choose에 그대로 넘기면 이어진다."""

    status: Literal["needs_template"] = "needs_template"
    request: PromptRequest
    task_type: NonEmptyStr
    task_confidence: Score
    keyword: NonEmptyStr
    templates: tuple[SavedTemplate, ...] = Field(min_length=1)


class NeedsAnswer(_ResultBase):
    """질문이 필요해 멈춘 상태. 답변과 함께 Pipeline.resume에 그대로 넘기면 이어진다."""

    status: Literal["needs_answer"] = "needs_answer"
    question: Question
    more_questions: tuple[Question, ...] = Field(
        default=(), description="이어서 물을 질문. 건너뛰어도 된다."
    )

    @property
    def questions(self) -> tuple[Question, ...]:
        return (self.question, *self.more_questions)

    @model_validator(mode="after")
    def _question_matches_decisions(self) -> Self:
        asked = [d.slot for d in self.decisions if d.action is Action.ASK]
        if sorted(asked) != sorted(q.slot for q in self.questions):
            raise ValueError("ask인 슬롯과 질문한 슬롯이 같아야 합니다")
        return self


class Completed(_ResultBase):
    """최적화 프롬프트가 완성된 상태."""

    status: Literal["completed"] = "completed"
    revised_instruction: NonEmptyStr | None = Field(
        default=None, description="모호한 표현을 정한 뜻으로 고친 지시문. 고친 곳이 없으면 None"
    )
    llm_directives: tuple[NonEmptyStr, ...] = Field(
        default=(), description="사전이 놓친 의도를 LLM이 보충한 지침 문장"
    )
    prompt: NonEmptyStr
    issues: tuple[ValidationIssue, ...] = Field(default=(), description="6단계 검사에서 찾은 문제")
    template: SavedTemplate | None = Field(default=None, description="사용자가 골라서 쓴 템플릿")
    template_changed: bool = Field(
        default=False, description="이번에 정한 조건이 템플릿과 달라 갱신할지 물어야 하는지"
    )

    @model_validator(mode="after")
    def _nothing_left_to_ask(self) -> Self:
        if any(d.action is Action.ASK for d in self.decisions):
            raise ValueError("완성된 결과에는 ask인 슬롯이 남아 있을 수 없습니다")
        return self


PipelineResult = Annotated[NeedsTemplate | NeedsAnswer | Completed, Field(discriminator="status")]


class Pipeline(Protocol):
    """파이프라인 파트가 구현하고 평가와 확인 화면이 사용한다."""

    def run(self, request: PromptRequest) -> PipelineResult: ...

    def choose(self, pending: NeedsTemplate, template_id: str | None = None) -> PipelineResult:
        """고른 템플릿으로 질문 없이 완성한다. None이면 템플릿 없이 처음부터 진행한다."""
        ...

    def resume(self, pending: NeedsAnswer, *answers: Answer) -> PipelineResult:
        """답하지 않은 질문은 기본값이나 빈칸으로 둔다."""
        ...

    def save_template(
        self,
        completed: Completed,
        keyword: str,
        answer: str | None = None,
        template_id: str | None = None,
    ) -> SavedTemplate:
        """사용자가 저장하겠다고 했을 때만 부른다. template_id가 있으면 그 템플릿을 갱신한다."""
        ...
