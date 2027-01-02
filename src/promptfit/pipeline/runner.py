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
from .analysis import Analysis, analyze, find_task, leftover
from .assembly import assemble, directives, known_meanings, revised_instruction
from .context import build_intent_input, memory_query
from .decision import decide, default_decision, drop_conflicts
from .intent import IntentJudge
from .intent.choice import Chooser, ChooserUnavailable, fill_scope, pick_task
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
        chooser: Chooser | None = None,
    ) -> None:
        self._memory = memory
        self._judge = judge or RuleJudge()
        self._refiner = refiner  # None이면 사전만 사용한다.
        self._chooser = chooser  # None이면 규칙만으로 판단한다.

    def run(self, request: PromptRequest) -> PipelineResult:
        request = split_request(request)
        chooser = self._chooser
        task = _task(request)
        if chooser:
            try:
                task = pick_task(chooser, request.instruction, task)
            except ChooserUnavailable:
                chooser = None  # 규칙으로 판단한 대로 이어 간다.
        analysis = analyze(request.instruction, request.document, request.mode, task)
        memories = (
            self._memory.search(memory_query(request, analysis)) if request.use_memory else []
        )
        prediction = self._judge.predict(build_intent_input(request, analysis, memories))
        if chooser:
            try:
                prediction = fill_scope(chooser, request.instruction, analysis, prediction)
            except ChooserUnavailable:
                chooser = None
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
            llm_down=self._chooser is not None and chooser is None,
        )

    def resume(self, pending: NeedsAnswer, *answers: Answer) -> PipelineResult:
        values = {answer.slot: answer.value for answer in answers}
        if unasked := values.keys() - {q.slot for q in pending.questions}:
            raise ValueError(f"묻지 않은 조건에 답했습니다: {', '.join(unasked)}")
        request = pending.request
        task = (pending.task_type, pending.task_confidence)
        analysis = analyze(request.instruction, request.document, request.mode, task)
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
        llm_down: bool = False,
    ) -> Completed:
        revised = revised_instruction(request.instruction, decisions, task_type)
        decisions = drop_conflicts(decisions, task_type, revised)
        llm_directives, llm_issues = self._refine(
            request.instruction, task_type, decisions, unresolved_slots, llm_down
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
        llm_down: bool,
    ) -> tuple[tuple[str, ...], tuple[ValidationIssue, ...]]:
        if self._refiner is None or task_type not in catalog.EDITING:
            return (), ()  # 새로 만들 때 남은 말은 놓친 의도가 아니라 재료이므로 요청 그대로 전달한다.
        final = {s.name: s.final_options for s in catalog.tasks()[task_type].slots}
        if any(d.value in final.get(d.slot, ()) for d in decisions):
            return (), ()  # "맞춤법만"이면 다른 지침을 더하지 않는다.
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
            if llm_down:  # 방금 답하지 않은 LLM을 또 기다리지 않는다.
                raise RefinerUnavailable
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


def _task(request: PromptRequest) -> tuple[str, float]:
    """작업 유형과 신뢰도. 사용자가 화면에서 고른 것이 있으면 그대로 따른다."""
    if request.task_type is None:
        return find_task(request.instruction, request.document is not None, request.mode)
    if request.task_type not in catalog.EDITING:
        raise ValueError(f"고를 수 없는 작업 유형입니다: {request.task_type}")
    return request.task_type, 1.0
