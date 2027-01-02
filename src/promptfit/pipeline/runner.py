"""전체 흐름 실행: 1~6단계를 연결하고, 질문이 필요하면 멈췄다가 답변을 받아 재개한다.

저장해 둔 템플릿이 요청에 맞으면 먼저 멈춰 고르게 한다(choose).
고르면 묻지 않고 추론해 완성하고, 고르지 않으면 유형 분류부터 진행한다.
"""

import logging

from ..contracts.memory import (
    MemoryDraft,
    MemoryKind,
    MemoryStore,
    SavedTemplate,
    TemplateDraft,
    TemplateStore,
)
from ..contracts.pipeline import (
    Action,
    Answer,
    Completed,
    Evidence,
    EvidenceSource,
    NeedsAnswer,
    NeedsTemplate,
    PipelineResult,
    PromptRequest,
    SlotDecision,
    ValidationIssue,
)
from . import catalog, reuse
from .analysis import FOLLOWUP, Analysis, analyze, find_task, leftover
from .assembly import assemble, directives, expression_of, known_meanings, revised_instruction
from .classify import Classifier
from .context import build_intent_input, memory_query
from .decision import decide, default_decision, drop_conflicts
from .intent import IntentJudge
from .intent.choice import Chooser, pick_task
from .intent.rules import RuleJudge
from .ollama import LLMUnavailable
from .refine import RefineInput, Refiner, RefinerUnavailable, accept
from .splitting import split_request
from .validation import validate

_log = logging.getLogger(__name__)


class PromptPipeline:
    """contracts.pipeline.Pipeline의 구현. 메모리, 판단기, LLM은 바꿔 끼울 수 있다."""

    def __init__(
        self,
        memory: MemoryStore,
        judge: IntentJudge | None = None,
        refiner: Refiner | None = None,
        chooser: Chooser | None = None,
        classifier: Classifier | None = None,
        templates: TemplateStore | None = None,
    ) -> None:
        self._memory = memory
        self._judge = judge or RuleJudge()
        self._refiner = refiner  # None이면 사전만 사용한다.
        self._chooser = chooser  # None이면 규칙만으로 판단한다.
        self._classifier = classifier  # None이면 사전과 규칙으로만 분류한다.
        self._templates = templates  # None이면 템플릿을 보여주거나 저장하지 않는다.

    def run(self, request: PromptRequest) -> PipelineResult:
        request = split_request(request)
        analysis = _analyze(request, self._pick_task(request))
        return self._offer(request, analysis) or self._start(request, analysis)

    def choose(self, pending: NeedsTemplate, template_id: str | None = None) -> PipelineResult:
        request = pending.request
        analysis = _analyze(request, (pending.task_type, pending.task_confidence))
        template = next((t for t in pending.templates if t.id == template_id), None)
        if template is None:
            if template_id is not None:
                raise ValueError("보여주지 않은 템플릿입니다")
            return self._start(request, analysis)
        if self._templates:
            self._templates.mark_used(request.user_id, template.id)
        if analysis.document_type is None:
            task = (analysis.task_type, analysis.task_confidence)
            analysis = _analyze(request, task, template.document_type)
        return self._start(request, analysis, template)

    def save_template(
        self,
        completed: Completed,
        keyword: str,
        answer: str | None = None,
        template_id: str | None = None,
    ) -> SavedTemplate:
        if self._templates is None:
            raise ValueError("템플릿 저장소가 없습니다")
        request = completed.request
        draft = TemplateDraft(
            user_id=request.user_id,
            keyword=keyword,
            task_type=completed.task_type,
            document_type=completed.document_type,
            instruction=request.instruction,
            document=request.document,
            conditions=reuse.conditions(completed.task_type, completed.decisions),
            prompt=completed.prompt,
            answer=answer,
        )
        return self._templates.save(draft, template_id)

    def _pick_task(self, request: PromptRequest) -> tuple[str, float]:
        """작업 유형과 신뢰도. 화면에서 고른 것, 규칙, LLM의 순서로 따른다.

        템플릿은 작업 유형이 같은 것만 보여주므로 템플릿을 찾기 전에 정한다.
        """
        if request.task_type is not None:
            if request.task_type not in catalog.EDITING:
                raise ValueError(f"고를 수 없는 작업 유형입니다: {request.task_type}")
            return request.task_type, 1.0
        task = find_task(request.instruction, request.document is not None, request.mode)
        if self._chooser is None:
            return task
        try:
            return pick_task(self._chooser, request.instruction, task)
        except LLMUnavailable as error:
            _log.warning("LLM으로 작업 유형을 고르지 못해 규칙으로 판단합니다: %s", error)
            return task

    def _offer(self, request: PromptRequest, analysis: Analysis) -> NeedsTemplate | None:
        """요청에 맞는 키워드의 템플릿이 있으면 고르게 한다."""
        if self._templates is None or not request.use_memory:
            return None
        if FOLLOWUP.search(request.instruction):
            return None  # "다시 써 줘"는 같은 대화에서 정한 조건을 이어 쓴다.
        keywords = self._templates.keywords(request.user_id, analysis.task_type)
        if not keywords:
            return None
        keyword = reuse.written_keyword(request.instruction, keywords)
        if keyword is None:
            try:
                if self._classifier is None:
                    raise LLMUnavailable("LLM을 쓰지 않습니다")
                keyword = self._classifier.keyword(request.instruction, keywords)
            except LLMUnavailable as error:
                if self._classifier is not None:
                    _log.warning("LLM으로 키워드를 고르지 못해 비슷한 요청을 찾습니다: %s", error)
                keyword = reuse.similar_keyword(request.instruction, keywords)
        if keyword is None:
            return None
        found = self._templates.search(request.user_id, keyword, analysis.task_type)
        if not found:
            return None
        return NeedsTemplate(
            request=request,
            task_type=analysis.task_type,
            task_confidence=analysis.task_confidence,
            keyword=keyword,
            templates=tuple(found),
        )

    def _classify(self, request: PromptRequest, analysis: Analysis) -> Analysis:
        """사전에서 글 종류를 찾지 못했으면 LLM에 묻는다."""
        known = analysis.document_type is not None or analysis.task_type == catalog.IMAGE
        if known or self._classifier is None:
            return analysis
        try:
            found = self._classifier.document_type(request.instruction, request.document)
        except LLMUnavailable as error:
            _log.warning("LLM으로 글 종류를 분류하지 못했습니다: %s", error)
            return analysis
        if found is None:
            return analysis
        return _analyze(request, (analysis.task_type, analysis.task_confidence), found)

    def _start(
        self, request: PromptRequest, analysis: Analysis, template: SavedTemplate | None = None
    ) -> PipelineResult:
        if template is None:
            analysis = self._classify(request, analysis)
        memories = (
            self._memory.search(memory_query(request, analysis)) if request.use_memory else []
        )
        prediction = self._judge.predict(build_intent_input(request, analysis, memories, template))
        result = decide(
            prediction,
            analysis.document_type,
            analysis.expressions,
            analysis.interview,
            has_document=request.document is not None,
            quotes=analysis.quotes,
            infer_only=template is not None,
        )
        if result.questions:
            return NeedsAnswer(
                request=request,
                task_type=prediction.task_type,
                task_confidence=prediction.task_confidence,
                document_type=analysis.document_type,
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
            template,
        )

    def resume(self, pending: NeedsAnswer, *answers: Answer) -> PipelineResult:
        values = {answer.slot: answer.value for answer in answers}
        if unasked := values.keys() - {q.slot for q in pending.questions}:
            raise ValueError(f"묻지 않은 조건에 답했습니다: {', '.join(unasked)}")
        request = pending.request
        task = (pending.task_type, pending.task_confidence)
        analysis = _analyze(request, task, pending.document_type)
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
        )

    def _complete(
        self,
        request: PromptRequest,
        analysis: Analysis,
        task_type: str,
        task_confidence: float,
        decisions: tuple[SlotDecision, ...],
        unresolved_slots: tuple[str, ...],
        template: SavedTemplate | None = None,
    ) -> Completed:
        revised = revised_instruction(request.instruction, decisions, task_type)
        decisions = drop_conflicts(decisions, task_type, revised)
        llm_directives, llm_issues = self._refine(
            request.instruction, task_type, decisions, unresolved_slots
        )
        prompt = assemble(
            request,
            task_type,
            decisions,
            unresolved_slots,
            analysis.document_type,
            llm_directives,
            template.answer if template else None,
        )
        completed = Completed(
            request=request,
            task_type=task_type,
            task_confidence=task_confidence,
            document_type=analysis.document_type,
            decisions=decisions,
            unresolved_slots=unresolved_slots,
            revised_instruction=revised if revised != request.instruction else None,
            llm_directives=llm_directives,
            prompt=prompt,
            issues=validate(prompt, request, task_type, decisions, analysis) + llm_issues,
            template=template,
            template_changed=template is not None
            and reuse.conditions(task_type, decisions) != template.conditions,
        )
        if request.use_memory:
            self._remember(completed)
        return completed

    def _refine(
        self,
        instruction: str,
        task_type: str,
        decisions: tuple[SlotDecision, ...],
        unresolved_slots: tuple[str, ...],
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
            return accept(self._refiner.refine(refine_input), refine_input), ()
        except RefinerUnavailable:
            message = "LLM을 쓰지 못해 사전으로 만든 지침만 넣었습니다."
            return (), (ValidationIssue(message=message),)

    def _remember(self, completed: Completed) -> None:
        """같은 대화에서 이어 쓸 값을 저장한다. 다른 대화에서는 사용자가 저장한 템플릿만 쓴다.

        지시나 답변, 이번에 고른 템플릿에서 나온 값만 저장하고, 기본값이나 추론한 값은 저장하지 않는다.
        """
        request = completed.request
        if request.conversation_id is None:
            return
        template_id = completed.template.id if completed.template else None
        for decision in completed.decisions:
            chosen = any(
                e.source in (EvidenceSource.USER_ANSWER, EvidenceSource.REQUEST)
                or (template_id is not None and e.memory_id == template_id)
                for e in decision.evidence
            )
            if decision.value is None or not chosen:
                continue
            common = {
                "user_id": request.user_id,
                "slot": decision.slot,
                "value": decision.value,
                "source_text": request.instruction,
                "user_confirmed": True,
                "conversation_id": request.conversation_id,
            }
            if expression := expression_of(decision.slot):
                scope = catalog.IMAGE if completed.task_type == catalog.IMAGE else None
                draft = MemoryDraft(
                    kind=MemoryKind.HABIT, expression=expression, task_type=scope, **common
                )
            else:
                draft = MemoryDraft(
                    kind=MemoryKind.CONFIRMED_VALUE,
                    task_type=completed.task_type,
                    document_type=completed.document_type,
                    **common,
                )
            self._memory.save(draft)


def _analyze(
    request: PromptRequest, task: tuple[str, float], document_type: str | None = None
) -> Analysis:
    """처음에 정한 작업 유형으로 분석한다. 멈췄다가 이어 갈 때 다시 고르지 않는다."""
    return analyze(request.instruction, request.document, request.mode, document_type, task)
