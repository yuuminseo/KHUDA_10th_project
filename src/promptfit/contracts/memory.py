"""메모리 항목과 템플릿의 형식, 파이프라인이 호출하는 메모리 인터페이스.

- MemoryStore: 같은 대화 안에서 정한 값
- TemplateStore: 사용자가 키워드를 붙여 저장한 템플릿. 다른 대화에서도 다시 쓴다.
"""

from enum import StrEnum
from typing import Annotated, Protocol

from pydantic import AwareDatetime, Field, StringConstraints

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


# --- 템플릿: 사용자가 저장하겠다고 한 결과 ---

Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class TemplateDraft(Contract):
    """저장할 템플릿. 입력(지시문, 원본)과 출력(조건, 프롬프트, 결과문)을 함께 담는다."""

    user_id: NonEmptyStr
    keyword: Keyword = Field(description="사용자가 정한 이름. 예: 수업 요약")
    task_type: NonEmptyStr
    document_type: NonEmptyStr | None = None
    instruction: NonEmptyStr
    document: NonEmptyStr | None = None
    conditions: dict[NonEmptyStr, NonEmptyStr] = Field(
        description="다시 쓸 조건. 핵심 내용이나 기한처럼 그 글에만 맞는 내용은 넣지 않는다."
    )
    prompt: NonEmptyStr = Field(description="그때 만든 최적화 프롬프트")
    answer: NonEmptyStr | None = Field(
        default=None, description="타겟 AI가 쓴 결과문. 템플릿을 고를 때 보여 주기만 하고 다음 프롬프트에는 넣지 않는다."
    )


class SavedTemplate(TemplateDraft):
    """저장된 템플릿. id, 시각, 사용 횟수는 메모리 파트가 부여한다."""

    id: NonEmptyStr
    use_count: int = Field(default=0, ge=0)
    last_used_at: AwareDatetime = Field(description="마지막으로 저장하거나 사용한 시각")


class TemplateKeyword(Contract):
    """저장된 키워드 하나. 새 요청이 어느 키워드에 맞는지 고를 때 쓴다."""

    keyword: Keyword
    instructions: tuple[NonEmptyStr, ...] = Field(
        default=(), description="이 키워드로 저장한 최근 지시문 몇 개"
    )


class TemplateStore(Protocol):
    """메모리 파트가 구현하고 파이프라인이 사용한다. 모두 해당 사용자의 것만 다룬다."""

    def keywords(
        self, user_id: str, task_type: str, document_type: str | None = None
    ) -> list[TemplateKeyword]:
        """이 작업 유형과 글 종류의 템플릿이 있는 키워드를 최근에 쓴 순서로 반환한다.

        글 종류는 요청과 템플릿 가운데 한쪽이라도 None이면 맞는 것으로 본다.
        """
        ...

    def search(
        self, user_id: str, keyword: str, task_type: str, document_type: str | None = None
    ) -> list[SavedTemplate]:
        """자주 쓴 것 2개와 최근 것 1개. 겹치면 그다음 것으로 채워 최대 3개를 반환한다.

        글 종류는 keywords()와 같은 방식으로 거른다.
        """
        ...

    def save(self, draft: TemplateDraft, template_id: str | None = None) -> SavedTemplate:
        """새로 저장한다. template_id가 있으면 그 템플릿을 갱신하고 사용 횟수는 유지한다.

        키워드마다 10개까지만 두고, 넘으면 오래 쓰지 않은 것부터 지운다.
        """
        ...

    def mark_used(self, user_id: str, template_id: str) -> None:
        """사용 횟수를 1 올린다. 이미 지워진 템플릿이면 아무 일도 하지 않는다."""
        ...
