"""파이프라인 개발용 임시 저장소. 프로그램을 끄면 사라지며, 메모리 파트의 구현으로 교체한다."""

from datetime import UTC, datetime
from uuid import uuid4

from ..contracts.memory import (
    MemoryDraft,
    MemoryItem,
    MemoryKind,
    MemoryQuery,
    RetrievedMemory,
    SavedTemplate,
    TemplateDraft,
    TemplateKeyword,
)

FREQUENT, RECENT = 2, 1  # 자주 쓴 것과 최근 것을 몇 개씩 보여줄지
MAX_PER_KEYWORD = 10
_INSTRUCTIONS = 3


class InMemoryStore:
    def __init__(self) -> None:
        self._items: dict[tuple, MemoryItem] = {}

    def search(self, query: MemoryQuery) -> list[RetrievedMemory]:
        found = [
            RetrievedMemory(item=item, relevance=relevance)
            for item in self._items.values()
            if (relevance := _relevance(item, query)) > 0
        ]
        found.sort(key=lambda m: (m.relevance, m.item.updated_at), reverse=True)
        return found[: query.limit]

    def save(self, draft: MemoryDraft) -> MemoryItem:
        scope = (
            draft.user_id,
            draft.kind,
            draft.slot,
            draft.expression,
            draft.task_type,
            draft.document_type,
            draft.conversation_id,
        )
        previous = self._items.get(scope)
        item = MemoryItem(
            **draft.model_dump(),
            id=previous.id if previous else uuid4().hex,
            updated_at=datetime.now(UTC),
        )
        self._items[scope] = item
        return item


def _relevance(item: MemoryItem, query: MemoryQuery) -> float:
    if item.user_id != query.user_id:
        return 0
    if item.conversation_id is not None and item.conversation_id != query.conversation_id:
        return 0
    if item.expression is not None:
        fits = item.task_type is None or item.task_type == query.task_type
        return 1.0 if fits and item.expression in query.expressions else 0
    if item.task_type and query.task_type and item.task_type != query.task_type:
        return 0
    if item.document_type and query.document_type and item.document_type != query.document_type:
        return 0
    return 0.9 if item.kind is MemoryKind.CONFIRMED_VALUE else 0.8


class InMemoryTemplates:
    """contracts.memory.TemplateStore의 임시 구현."""

    def __init__(self) -> None:
        self._items: dict[str, SavedTemplate] = {}

    def keywords(
        self, user_id: str, task_type: str, document_type: str | None = None
    ) -> list[TemplateKeyword]:
        groups: dict[str, list[SavedTemplate]] = {}
        for item in self._recent(user_id):
            if _fits(item, task_type, document_type):
                groups.setdefault(_same(item.keyword), []).append(item)
        return [
            TemplateKeyword(
                keyword=items[0].keyword,
                instructions=tuple(dict.fromkeys(i.instruction for i in items))[:_INSTRUCTIONS],
            )
            for items in groups.values()
        ]

    def search(
        self, user_id: str, keyword: str, task_type: str, document_type: str | None = None
    ) -> list[SavedTemplate]:
        recent = [i for i in self._recent(user_id, keyword) if _fits(i, task_type, document_type)]
        # 정렬은 순서를 유지하므로, 사용 횟수가 같으면 최근 것이 앞에 온다.
        frequent = sorted(recent, key=lambda i: i.use_count, reverse=True)[:FREQUENT]
        return frequent + [i for i in recent if i not in frequent][:RECENT]

    def save(self, draft: TemplateDraft, template_id: str | None = None) -> SavedTemplate:
        previous = self._items.get(template_id) if template_id else self._same_template(draft)
        if previous and previous.user_id != draft.user_id:
            previous = None
        fields = draft.model_dump()
        if previous and not draft.answer and previous.conditions == draft.conditions:
            fields["answer"] = previous.answer  # 조건이 그대로면 저장해 둔 결과문도 여전히 맞다.
        item = SavedTemplate(
            **fields,
            id=previous.id if previous else uuid4().hex,
            use_count=previous.use_count if previous else 0,
            last_used_at=datetime.now(UTC),
        )
        self._items.pop(item.id, None)
        self._items[item.id] = item
        for old in self._recent(draft.user_id, draft.keyword)[MAX_PER_KEYWORD:]:
            self._items.pop(old.id, None)
        return item

    def mark_used(self, user_id: str, template_id: str) -> None:
        item = self._items.get(template_id)
        if item and item.user_id == user_id:
            del self._items[template_id]
            self._items[template_id] = item.model_copy(
                update={"use_count": item.use_count + 1, "last_used_at": datetime.now(UTC)}
            )

    def _recent(self, user_id: str, keyword: str | None = None) -> list[SavedTemplate]:
        """최근에 쓴 순서. 쓰거나 저장할 때마다 맨 뒤로 옮기므로 시각이 같아도 순서가 맞다."""
        return [
            item
            for item in reversed(list(self._items.values()))
            if item.user_id == user_id and (keyword is None or _same(item.keyword) == _same(keyword))
        ]

    def _same_template(self, draft: TemplateDraft) -> SavedTemplate | None:
        """키워드와 조건이 같은 템플릿을 여러 개 쌓지 않는다."""
        return next(
            (
                item
                for item in self._recent(draft.user_id, draft.keyword)
                if (item.task_type, item.document_type, item.conditions)
                == (draft.task_type, draft.document_type, draft.conditions)
            ),
            None,
        )


def _fits(item: SavedTemplate, task_type: str, document_type: str | None) -> bool:
    """작업 유형은 같아야 하고, 글 종류는 한쪽이라도 모르면 맞는 것으로 본다."""
    if item.task_type != task_type:
        return False
    return None in (document_type, item.document_type) or item.document_type == document_type


def _same(keyword: str) -> str:
    """"수업요약"과 "수업 요약"을 같은 키워드로 본다."""
    return "".join(keyword.split()).casefold()
