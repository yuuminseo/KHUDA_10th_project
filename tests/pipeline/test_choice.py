"""규칙이 확신하지 못할 때만 LLM에 묻고, 고른 값을 확정하거나 저장하지 않는지 확인한다."""

import pytest

from promptfit.contracts.pipeline import Action, Answer, EvidenceSource, PromptMode, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog, ollama
from promptfit.pipeline.intent.choice import SCOPE, TASK, ChooserUnavailable, OllamaChooser
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "비밀 본문이다. 기온이 오르고 있다."


class FakeChooser:
    def __init__(self, **picks):
        self.picks = {"작업": None, SCOPE: None} | {k.replace("_", " "): v for k, v in picks.items()}
        self.calls = []

    def choose(self, name, options, instruction):
        self.calls.append((name, options, instruction))
        return self.picks[name]


class BrokenChooser:
    calls = 0

    def choose(self, name, options, instruction):
        self.calls += 1
        raise ChooserUnavailable("연결 실패")


class FakeRefiner:
    calls = 0

    def refine(self, refine_input):
        self.calls += 1
        return ()


def run(chooser, instruction, memory=None, refiner=None, **fields):
    pipeline = PromptPipeline(memory or InMemoryStore(), chooser=chooser, refiner=refiner)
    request = {"user_id": "u", "document": DOCUMENT, "target_model": "gpt", "mode": PromptMode.REVISE}
    return pipeline.run(PromptRequest(instruction=instruction, **(request | fields)))


def by_slot(result):
    return {d.slot: d for d in result.decisions}


def test_unsure_task_is_chosen_and_its_conditions_are_used():
    result = run(FakeChooser(작업="요약"), "결론만 뽑아줘")
    assert result.task_type == "요약"
    assert result.task_confidence < 1  # 화면에서 확인받을 수 있게 확정하지 않는다
    assert "분량" in [q.slot for q in result.questions] and SCOPE not in by_slot(result)


@pytest.mark.parametrize(
    "instruction",
    ["3줄로 요약해줘", "맞춤법만 고쳐줘", "이 보고서 좀 자연스럽게 다듬어 줘", "이거 좀 정리해 줘", "이 자료 정리해줘"],
)
def test_clear_or_clueless_requests_do_not_call_the_model(instruction):
    chooser = FakeChooser()
    run(chooser, instruction)
    assert chooser.calls == []


@pytest.mark.parametrize("mode", [PromptMode.GENERATE, PromptMode.IMAGE])
def test_new_text_and_images_do_not_call_the_model(mode):
    chooser = FakeChooser()
    run(chooser, "동아리 홍보용으로 멋진 거 하나 부탁해", mode=mode, document=None)
    assert chooser.calls == []


def test_document_is_not_sent():
    chooser = FakeChooser()
    run(chooser, "흐름이 끊겨")
    run(chooser, "틀린 데 고쳐줘")
    assert [name for name, *_ in chooser.calls] == [TASK, SCOPE]
    assert "비밀" not in str(chooser.calls)


def test_model_that_does_not_know_keeps_the_rules():
    with_model, without = run(FakeChooser(), "흐름이 끊겨"), run(None, "흐름이 끊겨")
    assert with_model == without


def test_chosen_scope_is_inferred_not_confirmed():
    result = run(FakeChooser(수정_범위="문단 구성까지"), "단락 배치가 이상해 고쳐줘")
    assert result.status == "completed"
    scope = by_slot(result)[SCOPE]
    assert (scope.action, scope.value) == (Action.INFER, "문단 구성까지")
    assert scope.evidence[0].source is EvidenceSource.MODEL


def test_spelling_only_is_confirmed_by_the_user():
    result = run(FakeChooser(수정_범위="맞춤법만"), "낱말만 자연스러운 걸로 고쳐줘")
    assert result.question.slot == SCOPE and result.question.options[0] == "맞춤법만"


def test_scope_is_not_guessed_on_top_of_a_guessed_task():
    result = run(FakeChooser(작업="교정", 수정_범위="문단 구성까지"), "길어서 못 읽겠어")
    assert result.task_type == "교정" and SCOPE in [q.slot for q in result.questions]


def test_chosen_value_is_not_remembered():
    memory = InMemoryStore()
    run(FakeChooser(수정_범위="문단 구성까지"), "단락 배치가 이상해 고쳐줘", memory, conversation_id="c")
    again = run(None, "이 글 고쳐줘", memory, conversation_id="c")
    assert SCOPE in [q.slot for q in again.questions]


def test_answered_scope_wins_over_the_model():
    memory, chooser = InMemoryStore(), FakeChooser(수정_범위="맞춤법만")
    pipeline = PromptPipeline(memory)
    pending = run(None, "이 글 고쳐줘", memory, conversation_id="c")
    pipeline.resume(pending, Answer(slot=SCOPE, value="문단 구성까지"))
    result = run(chooser, "틀린 데 고쳐줘", memory, conversation_id="c")
    assert by_slot(result)[SCOPE].value == "문단 구성까지" and chooser.calls == []


def test_resume_keeps_the_chosen_task():
    chooser = FakeChooser(작업="요약")
    pending = run(chooser, "결론만 뽑아줘")
    done = PromptPipeline(InMemoryStore(), chooser=BrokenChooser()).resume(
        pending, Answer(slot="분량", value="3줄 이내")
    )
    assert done.task_type == "요약" and "요약" in done.prompt and "3줄 이내" in done.prompt


def test_broken_model_is_asked_once_and_rules_continue():
    chooser, refiner = BrokenChooser(), FakeRefiner()
    result = run(chooser, "흐름이 끊겨", refiner=refiner)
    assert (chooser.calls, refiner.calls) == (1, 0)
    assert result == run(None, "흐름이 끊겨")


def test_broken_model_is_reported_when_the_prompt_is_finished():
    memory, refiner = InMemoryStore(), FakeRefiner()
    pending = run(None, "이 글 고쳐줘", memory, conversation_id="c")
    PromptPipeline(memory).resume(pending, Answer(slot=SCOPE, value="문장 표현까지"))
    result = run(BrokenChooser(), "흐름이 끊겨", memory, refiner, conversation_id="c")
    assert result.status == "completed" and refiner.calls == 0
    assert any("LLM을 쓰지 못해" in issue.message for issue in result.issues)


def test_user_choice_wins_over_rules_and_model():
    chooser = FakeChooser(작업="교정")
    result = run(chooser, "결론만 뽑아줘", task_type="요약")
    assert (result.task_type, result.task_confidence) == ("요약", 1) and chooser.calls == []
    assert run(None, "3줄로 요약해줘", task_type="교정").task_type == "교정"
    with pytest.raises(ValueError):
        run(None, "결론만 뽑아줘", task_type="작성")


def test_guides_list_every_option():
    scope = next(s for s in catalog.tasks()["교정"].slots if s.name == SCOPE)
    for name, options in ((TASK, catalog.EDITING), (SCOPE, scope.options)):
        for option in (*options, "모름"):
            assert f"\n- {option}:" in catalog.choice_guide(name)


@pytest.mark.parametrize(
    ("answer", "expected"), [('{"작업": "요약"}', "요약"), ('{"작업": "모름"}', None)]
)
def test_ollama_answer(monkeypatch, answer, expected):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: answer)
    assert OllamaChooser().choose(TASK, catalog.EDITING, "결론만 뽑아줘") == expected


@pytest.mark.parametrize("answer", ["요약", '{"작업": "번역"}', "{}"])
def test_unreadable_answer(monkeypatch, answer):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: answer)
    with pytest.raises(ChooserUnavailable):
        OllamaChooser().choose(TASK, catalog.EDITING, "결론만 뽑아줘")
