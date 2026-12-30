"""파이프라인 개발용 임시 저장소. 프로그램을 끄면 사라지며, 메모리 파트의 구현으로 교체한다."""

from datetime import UTC, datetime
from uuid import uuid4

from ..contracts.memory import MemoryDraft, MemoryItem, MemoryKind, MemoryQuery, RetrievedMemory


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
    if item.expression is not None:
        fits = item.task_type is None or item.task_type == query.task_type
        return 1.0 if fits and item.expression in query.expressions else 0
    if item.conversation_id is not None and item.conversation_id != query.conversation_id:
        return 0
    if item.task_type and query.task_type and item.task_type != query.task_type:
        return 0
    if item.document_type and query.document_type and item.document_type != query.document_type:
        return 0
    return 0.9 if item.kind is MemoryKind.CONFIRMED_VALUE else 0.8
