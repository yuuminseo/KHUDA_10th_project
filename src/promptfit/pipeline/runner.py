"""전체 흐름 실행: 1~6단계를 연결하고, 질문이 필요하면 멈췄다가 답변을 받아 재개한다."""

from ..contracts.memory import MemoryDraft, MemoryKind, MemoryStore
from ..contracts.pipeline import (
    Action,
    Answer,
    Completed,
    Evidence,
    EvidenceSource,
    NeedsAnswer,
    PipelineResult,
    PromptRequest,
    SlotDecision,
    ValidationIssue,
)
from . import catalog
from .analysis import Analysis, analyze, leftover
from .assembly import assemble, directives, known_meanings, revised_instruction
from .context import build_intent_input, memory_query
from .decision import decide, default_decision, drop_conflicts
from .intent import IntentJudge
from .intent.rules import RuleJudge
from .refine import RefineInput, Refiner, RefinerUnavailable, accept
from .splitting import split_request
from .validation import validate


class PromptPipeline:
    """contracts.pipeline.Pipeline의 구현. 메모리, 판단기, LLM은 바꿔 끼울 수 있다."""

    def __init__(
        self,
        memory: MemoryStore,
        judge: IntentJudge | None = None,
        refiner: Refiner | None = None,
    ) -> None:
        self._memory = memory
        self._judge = judge or RuleJudge()
        self._refiner = refiner  # None이면 사전만 사용한다.

    def run(self, request: PromptRequest) -> PipelineResult:
        request = split_request(request)
        analysis = analyze(request.instruction, request.document, request.mode)
        memories = (
            self._memory.search(memory_query(request, analysis)) if request.use_memory else []
        )
        prediction = self._judge.predict(build_intent_input(request, analysis, memories))
        result = decide(
            prediction,
            analysis.document_type,
            analysis.expressions,
            analysis.interview,
            has_document=request.document is not None,
            quotes=analysis.quotes,
        )
        if result.questions:
            return NeedsAnswer(
                request=request,
                task_type=prediction.task_type,
                task_confidence=prediction.task_confidence,
                decisions=result.decisions,
                unresolved_slots=result.unresolved_slots,
                question=result.questions[0],
                more_questions=result.questions[1:],
            )
        return self._complete(
            request,
            analysis,
            prediction.task_type,
            prediction.task_confidence,
            result.decisions,
            result.unresolved_slots,
        )

    def resume(self, pending: NeedsAnswer, *answers: Answer) -> PipelineResult:
        values = {answer.slot: answer.value for answer in answers}
        if unasked := values.keys() - {q.slot for q in pending.questions}:
            raise ValueError(f"묻지 않은 조건에 답했습니다: {', '.join(unasked)}")
        request = pending.request
        analysis = analyze(request.instruction, request.document, request.mode)
        finished = any(values.get(q.slot) in q.final_options for q in pending.questions)
        decisions: list[SlotDecision] = []
        skipped: list[str] = []
        for decision in pending.decisions:
            if decision.action is not Action.ASK:
                decisions.append(decision)
            elif value := values.get(decision.slot):
                decisions.append(
                    SlotDecision(
                        slot=decision.slot,
                        action=Action.CONFIRM,
                        value=value,
                        confidence=1,
                        evidence=(Evidence(source=EvidenceSource.USER_ANSWER, text=value),),
                    )
                )
            elif default := default_decision(
                decision.slot, pending.task_type, analysis.document_type
            ):
                decisions.append(default)
            elif finished:
                continue
            elif (question := analysis.interview.get(decision.slot)) is None or question.required:
                skipped.append(decision.slot)
        return self._complete(
            request,
            analysis,
            pending.task_type,
            pending.task_confidence,
            tuple(decisions),
            (*pending.unresolved_slots, *skipped),
            expressions={q.slot: q.expression for q in pending.questions if q.expression},
        )

    def _complete(
        self,
        request: PromptRequest,
        analysis: Analysis,
        task_type: str,
        task_confidence: float,
        decisions: tuple[SlotDecision, ...],
        unresolved_slots: tuple[str, ...],
        expressions: dict[str, str] | None = None,
    ) -> Completed:
        revised = revised_instruction(request.instruction, decisions, task_type)
        decisions = drop_conflicts(decisions, task_type, revised)
        llm_directives, llm_issues = self._refine(
            request.instruction, task_type, decisions, unresolved_slots
        )
        prompt = assemble(
            request, task_type, decisions, unresolved_slots, analysis.document_type, llm_directives
        )
        completed = Completed(
            request=request,
            task_type=task_type,
            task_confidence=task_confidence,
            decisions=decisions,
            unresolved_slots=unresolved_slots,
            revised_instruction=revised if revised != request.instruction else None,
            llm_directives=llm_directives,
            prompt=prompt,
            issues=validate(prompt, request, task_type, decisions, analysis) + llm_issues,
        )
        if request.use_memory:
            self._remember(completed, analysis.document_type, expressions or {})
        return completed

    def _refine(
        self,
        instruction: str,
        task_type: str,
        decisions: tuple[SlotDecision, ...],
        unresolved_slots: tuple[str, ...],
    ) -> tuple[tuple[str, ...], tuple[ValidationIssue, ...]]:
        if self._refiner is None or task_type in (catalog.WRITING, catalog.IMAGE):
            return (), ()  # 새로 만들 때 남은 말은 놓친 의도가 아니라 재료이므로 요청 그대로 전달한다.
        meanings = known_meanings(decisions)
        missed = leftover(instruction, task_type, meanings)
        if not missed:
            return (), ()
        refine_input = RefineInput(
            instruction=revised_instruction(instruction, decisions),
            leftover=missed,
            directives=tuple(directives(decisions, unresolved_slots).values()),
        )
        try:
            return accept(self._refiner.refine(refine_input), refine_input), ()
        except RefinerUnavailable:
            message = "LLM을 쓰지 못해 사전으로 만든 지침만 넣었습니다."
            return (), (ValidationIssue(message=message),)

    def _remember(
        self, completed: Completed, document_type: str | None, expressions: dict[str, str]
    ) -> None:
        """지시나 답변에서 나온 값만 저장한다. 메모리, 원본 글, 기본값에서 온 값은 저장하지 않는다."""
        request = completed.request
        for decision in completed.decisions:
            if decision.value is None:
                continue
            answered = any(e.source is EvidenceSource.USER_ANSWER for e in decision.evidence)
            requested = any(e.source is EvidenceSource.REQUEST for e in decision.evidence)
            common = {
                "user_id": request.user_id,
                "slot": decision.slot,
                "value": decision.value,
                "source_text": request.instruction,
                "user_confirmed": True,
            }
            if answered and (expression := expressions.get(decision.slot)):
                scope = catalog.IMAGE if completed.task_type == catalog.IMAGE else None
                self._memory.save(
                    MemoryDraft(
                        kind=MemoryKind.HABIT, expression=expression, task_type=scope, **common
                    )
                )
            elif (answered or requested) and request.conversation_id is not None:
                # 주제나 분량은 그 작업에만 맞으므로 같은 대화 안에서만 다시 쓴다.
                self._memory.save(
                    MemoryDraft(
                        kind=MemoryKind.CONFIRMED_VALUE,
                        task_type=completed.task_type,
                        document_type=document_type,
                        conversation_id=request.conversation_id,
                        **common,
                    )
                )
