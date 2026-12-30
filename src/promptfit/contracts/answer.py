"""답변 검사의 입출력 형식: 원본 문서와 AI의 답변을 받아 확인이 필요한 곳을 돌려준다."""

from enum import StrEnum

from pydantic import Field

from ._base import Contract, NonEmptyStr


class AnswerCheckRequest(Contract):
    document: NonEmptyStr
    answer: NonEmptyStr
    task_type: NonEmptyStr | None = Field(default=None, description="프롬프트를 만들 때 판단한 작업 유형")
    conditions: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict, description="프롬프트에 넣은 조건(슬롯 이름과 값). 분량과 말투만 검사한다."
    )


class FindingKind(StrEnum):
    NUMBER = "number"
    LENGTH = "length"
    ENDING = "ending"


class AnswerFinding(Contract):
    kind: FindingKind
    message: NonEmptyStr
    sentences: tuple[NonEmptyStr, ...] = Field(default=(), description="해당하는 답변 문장")


class AnswerCheck(Contract):
    """규칙으로 찾은 문제와, LLM이 하나씩 확인할 문장."""

    findings: tuple[AnswerFinding, ...] = ()
    sentences: tuple[NonEmptyStr, ...] = ()


class SentenceCheckRequest(Contract):
    document: NonEmptyStr
    sentence: NonEmptyStr


class SentenceCheck(Contract):
    supported: bool = Field(description="False면 원본에 없는 내용이거나 뜻이 달라졌을 수 있다.")
    closest: NonEmptyStr | None = Field(default=None, description="비교해 볼 원본의 가장 비슷한 문장")
