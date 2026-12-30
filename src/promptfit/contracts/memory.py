"""메모리 항목 형식과, 파이프라인이 호출하는 메모리 검색/저장 인터페이스."""

from enum import StrEnum
from typing import Protocol

from pydantic import AwareDatetime, Field

from ._base import Contract, NonEmptyStr, Score


class MemoryKind(StrEnum):
    CONFIRMED_VALUE = "confirmed_value"  # 확정 값: 특정 작업에서 사용자가 정한 값
    HABIT = "habit"  # 사용자 습관: 여러 작업에 공통으로 적용하는 선택


class MemoryDraft(Contract):
    """저장을 요청할 때 넘기는 내용."""

    user_id: NonEmptyStr
    kind: MemoryKind
    slot: NonEmptyStr
    value: NonEmptyStr
    source_text: NonEmptyStr = Field(description="값의 근거가 된 원문. 확인 화면에서 보여준다.")
    user_confirmed: bool = Field(description="False면 확정하지 않은 후보로 취급한다.")
    expression: NonEmptyStr | None = Field(
        default=None, description="값이 풀이하는 모호한 표현. 예: 깔끔하게"
    )
    task_type: NonEmptyStr | None = Field(default=None, description="None이면 모든 작업에 적용")
    document_type: NonEmptyStr | None = Field(default=None, description="None이면 모든 문서에 적용")
    conversation_id: NonEmptyStr | None = None


class MemoryItem(MemoryDraft):
    """저장된 메모리. id와 시각은 메모리 파트가 부여한다."""

    id: NonEmptyStr
    updated_at: AwareDatetime


class MemoryQuery(Contract):
    """1단계 분석 결과로 만든 검색 조건. 알 수 없는 값은 None으로 둔다."""

    user_id: NonEmptyStr
    instruction: NonEmptyStr
    task_type: NonEmptyStr | None = None
    document_type: NonEmptyStr | None = None
    conversation_id: NonEmptyStr | None = None
    expressions: tuple[NonEmptyStr, ...] = Field(
        default=(), description="지시에서 찾은 모호한 표현"
    )
    limit: int = Field(default=10, ge=1)


class RetrievedMemory(Contract):
    item: MemoryItem
    relevance: Score


class MemoryStore(Protocol):
    """메모리 파트가 구현하고 파이프라인이 사용한다."""

    def search(self, query: MemoryQuery) -> list[RetrievedMemory]:
        """해당 사용자의 관련 메모리를 관련도가 높은 순으로 반환한다. 없으면 빈 목록."""
        ...

    def save(self, draft: MemoryDraft) -> MemoryItem:
        """메모리를 저장한다. 같은 적용 범위의 기존 값이 있으면 새 값으로 바꾼다."""
        ...
