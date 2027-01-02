"""규칙이 작업 유형을 확신하지 못할 때만 LLM에 묻고, 고른 작업을 끝까지 유지하는지 확인한다."""

import json

import pytest

from promptfit.contracts.pipeline import Answer, NeedsTemplate, PromptMode, PromptRequest
from promptfit.memory.in_memory import InMemoryStore, InMemoryTemplates
from promptfit.pipeline import catalog, ollama
from promptfit.pipeline.intent.choice import OllamaChooser
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "비밀 본문이다. 기온이 오르고 있다."
SCOPE = "수정 범위"


class FakeChooser:
    def __init__(self, picked=None):
        self.picked = picked
        self.calls = []

    def task(self, instruction):
        self.calls.append(instruction)
        return self.picked


class BrokenChooser(FakeChooser):
    def task(self, instruction):
        super().task(instruction)
        raise ollama.LLMUnavailable("연결 실패")


class FakeRefiner:
    calls = 0

    def refine(self, refine_input):
        self.calls += 1
        return ()


def ask(instruction, **fields):
    request = {"user_id": "u", "document": DOCUMENT, "target_model": "gpt", "mode": PromptMode.REVISE}
    return PromptRequest(instruction=instruction, **(request | fields))


def run(chooser, instruction, **fields):
    return PromptPipeline(InMemoryStore(), chooser=chooser).run(ask(instruction, **fields))


def slots(result):
    return [q.slot for q in result.questions]


def test_unsure_task_is_chosen_and_its_conditions_are_used():
    result = run(FakeChooser("요약"), "결론만 뽑아줘")
    assert result.task_type == "요약"
    assert result.task_confidence < 1  # 화면에서 확인받을 수 있게 확정하지 않는다
    assert "분량" in slots(result) and SCOPE not in slots(result)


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


def test_only_the_instruction_is_sent():
    chooser = FakeChooser()
    run(chooser, "흐름이 끊겨")
    assert chooser.calls == ["흐름이 끊겨"]


@pytest.mark.parametrize("instruction", ["단락 배치가 이상해 고쳐줘", "틀린 데 고쳐줘"])
def test_scope_is_asked_to_the_user_not_the_model(instruction):
    chooser = FakeChooser()
    result = run(chooser, instruction)
    assert chooser.calls == [] and SCOPE in slots(result)


def test_scope_is_asked_even_when_the_task_was_chosen():
    result = run(FakeChooser("교정"), "길어서 못 읽겠어")
    assert result.task_type == "교정" and SCOPE in slots(result)


@pytest.mark.parametrize("chooser", [FakeChooser(), BrokenChooser()])
def test_unknown_or_broken_model_keeps_the_rules(chooser):
    assert run(chooser, "흐름이 끊겨") == run(None, "흐름이 끊겨")
    assert len(chooser.calls) == 1


def test_resume_keeps_the_chosen_task():
    pending = run(FakeChooser("요약"), "결론만 뽑아줘")
    again = BrokenChooser()
    done = PromptPipeline(InMemoryStore(), chooser=again).resume(
        pending, Answer(slot="분량", value="3줄 이내")
    )
    assert done.task_type == "요약" and "요약" in done.prompt and "3줄 이내" in done.prompt
    assert again.calls == []


def test_user_choice_wins_over_rules_and_model():
    chooser = FakeChooser("교정")
    result = run(chooser, "결론만 뽑아줘", task_type="요약")
    assert (result.task_type, result.task_confidence) == ("요약", 1) and chooser.calls == []
    assert run(None, "3줄로 요약해줘", task_type="교정").task_type == "교정"
    with pytest.raises(ValueError):
        run(None, "결론만 뽑아줘", task_type="작성")


@pytest.mark.parametrize("use_template", [True, False])
def test_templates_follow_the_chosen_task(use_template):
    """규칙만으로는 교정으로 보는 요청도, LLM이 요약으로 고르면 요약 템플릿을 보여주고 그대로 이어 간다."""
    chooser = FakeChooser("요약")
    pipeline = PromptPipeline(InMemoryStore(), chooser=chooser, templates=InMemoryTemplates())
    first = pipeline.run(ask("결론만 뽑아줘"))
    done = pipeline.resume(first, Answer(slot="분량", value="3줄 이내"))
    saved = pipeline.save_template(done, "결론")

    offer = pipeline.run(ask("결론만 뽑아줘"))
    assert offer.status == "needs_template" and offer.task_type == "요약"
    offer = NeedsTemplate.model_validate_json(offer.model_dump_json())
    calls = len(chooser.calls)
    result = pipeline.choose(offer, saved.id if use_template else None)
    assert len(chooser.calls) == calls  # 다시 고르지 않는다
    assert (result.task_type, result.task_confidence) == ("요약", offer.task_confidence)
    assert result.status == ("completed" if use_template else "needs_answer")


def test_classified_document_type_keeps_the_chosen_task():
    class Classifier:
        def document_type(self, instruction, document):
            return "보고서"

        def keyword(self, instruction, keywords):
            return None

    pipeline = PromptPipeline(InMemoryStore(), chooser=FakeChooser("요약"), classifier=Classifier())
    result = pipeline.run(ask("결론만 뽑아줘"))
    assert (result.task_type, result.document_type) == ("요약", "보고서")


def test_spelling_only_adds_no_llm_directives():
    refiner = FakeRefiner()
    PromptPipeline(InMemoryStore(), refiner=refiner).run(ask("둘째 문단이 이상한데 맞춤법만 고쳐줘"))
    assert refiner.calls == 0


def test_guide_lists_every_option():
    for option in (*catalog.EDITING, "모름"):
        assert f"\n- {option}:" in catalog.guide("task")


@pytest.mark.parametrize(("answer", "expected"), [("요약", "요약"), ("모름", None)])
def test_ollama_answer(monkeypatch, answer, expected):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: json.dumps({"작업": answer}))
    assert OllamaChooser().task("결론만 뽑아줘") == expected


@pytest.mark.parametrize("answer", ["요약", '{"작업": "번역"}', "{}"])
def test_unreadable_answer(monkeypatch, answer):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: answer)
    with pytest.raises(ollama.LLMUnavailable):
        OllamaChooser().task("결론만 뽑아줘")
