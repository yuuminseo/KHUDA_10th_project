"""AI별 공식 가이드에서 가져온 구조가 유지되는지 확인한다. 근거는 resources/README.md에 있다."""

import pytest

from promptfit.contracts.pipeline import Answer, NeedsAnswer, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "기온이 오르고 있다.\n\n농업 생산량이 줄었다."
OUTPUT = "수정된 문서 전체만 바로 출력합니다"
PRINCIPLE = "사실, 수치, 출처를 추가하지 않습니다"
DIRECTIVE = "번역투와 어색한 표현을 우리말답게"


def prompt_for(model, instruction="자연스럽게 다듬어 줘", answer=None, document=DOCUMENT):
    pipeline = PromptPipeline(InMemoryStore())
    result = pipeline.run(
        PromptRequest(user_id="u1", instruction=instruction, document=document, target_model=model)
    )
    if isinstance(result, NeedsAnswer):
        question = next((q for q in result.questions if q.expression), result.question)
        value = answer or (question.options or ("신입생 환영회",))[0]
        result = pipeline.resume(result, Answer(slot=question.slot, value=value))
    assert result.issues == ()
    return result.prompt


def in_order(prompt, *parts):
    positions = [prompt.index(part) for part in parts]
    return positions == sorted(positions)


def test_claude_puts_document_first_and_request_last():
    prompt = prompt_for("claude")
    assert in_order(prompt, "당신은", DOCUMENT, "<example>", PRINCIPLE, DIRECTIVE, OUTPUT)


def test_gpt_puts_context_last_and_starts_without_examples():
    prompt = prompt_for("gpt")
    assert in_order(prompt, "# 역할", "# 지침", DIRECTIVE, PRINCIPLE, OUTPUT, "# 맥락", DOCUMENT)
    assert "<example>" not in prompt


def test_gemini_puts_constraints_first_and_task_last():
    prompt = prompt_for("gemini")
    assert in_order(
        prompt, "<role>", PRINCIPLE, OUTPUT, "<example>", DOCUMENT, "위 원본 문서를", DIRECTIVE
    )
    assert '요청의 "자연스럽게"는 "번역투와 어색한 표현 없이"라는 뜻입니다.' in prompt
    assert "\n#" not in prompt  # 태그와 마크다운 제목을 섞지 않는다


@pytest.mark.parametrize("model", ["claude", "gemini"])
def test_examples_match_the_chosen_condition(model):
    assert "금세 끝날 줄" in prompt_for(model, "맞춤법만 고쳐줘")
    assert "금세 끝날 줄" not in prompt_for(model, "문장만 다듬어 줘")
    assert "문을 닫아요" in prompt_for(model, "말투 바꿔줘", "쉽고 친근하게")
    # 맞는 예시가 없으면 빈 칸을 남기지 않는다.
    assert "example" not in prompt_for(model, "문단 구성도 고쳐줘")


@pytest.mark.parametrize("model", ["claude", "gpt", "gemini"])
def test_new_text_has_no_leftover_document_section(model):
    prompt = prompt_for(model, "신입생에게 보낼 동아리 홍보 글 A4 1장으로 써줘", document=None)
    assert not any(part in prompt for part in ("<document>", "<context>", "원본 문서", "example"))


def test_every_example_can_be_chosen():
    for task in catalog.tasks().values():
        slots = {spec.name: {*spec.options, *spec.defaults.values()} for spec in task.slots}
        for example in task.examples:
            assert example.value in slots[example.slot]
