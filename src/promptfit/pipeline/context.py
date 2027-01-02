"""2단계. 요청과 검색된 메모리, 사용자가 고른 템플릿을 결합해 의도 판단 모델의 입력을 구성한다."""

from ..contracts.memory import MemoryQuery, RetrievedMemory, SavedTemplate
from ..contracts.pipeline import IntentInput, PromptRequest
from .analysis import Analysis


def memory_query(request: PromptRequest, analysis: Analysis) -> MemoryQuery:
    return MemoryQuery(
        user_id=request.user_id,
        instruction=request.instruction,
        task_type=analysis.task_type,
        document_type=analysis.document_type,
        conversation_id=request.conversation_id,
        expressions=analysis.expressions,
        limit=30,
    )


def build_intent_input(
    request: PromptRequest,
    analysis: Analysis,
    memories: list[RetrievedMemory],
    template: SavedTemplate | None = None,
) -> IntentInput:
    return IntentInput(
        instruction=request.instruction,
        has_document=request.document is not None,
        mode=request.mode,
        task_type=analysis.task_type,
        task_confidence=analysis.task_confidence,
        document_type=analysis.document_type,
        document_tone=analysis.document_tone,
        explicit_slots=analysis.explicit_slots,
        expressions=analysis.expressions,
        relevant_memory=tuple(memories),
        askable=tuple(analysis.interview),
        template=template,
    )
