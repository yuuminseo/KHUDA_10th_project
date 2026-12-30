"""지시문이 구체적인 지침 문장으로 바뀌는지 확인한다."""

import pytest

from promptfit.contracts.pipeline import Answer, PromptRequest, expression_slot
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog
from promptfit.pipeline.assembly import directive
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "기후 변화의 영향\n\n기온이 오르고 있다. 농업 생산량이 줄어든 것으로 나타났다."


def run(instruction, answer=None):
    pipeline = PromptPipeline(InMemoryStore())
    text = f"{DOCUMENT}\n\n{instruction}"
    result = pipeline.run(PromptRequest(user_id="u1", instruction=text, target_model="claude"))
    if answer:
        question = next((q for q in result.questions if q.expression), result.question)
        result = pipeline.resume(result, Answer(slot=question.slot, value=answer))
    return result


def test_vague_instruction_becomes_directives():
    result = run("이 보고서 좀 자연스럽게 다듬어 줘", "번역투와 어색한 표현 없이")
    assert result.revised_instruction == "이 보고서 좀 번역투와 어색한 표현 없이 다듬어 줘"
    prompt = result.prompt
    assert result.revised_instruction in prompt
    assert "자연스럽게" not in prompt
    directives = prompt.split("<instructions>")[1].split("</instructions>")[0]
    assert "문단의 순서와 구성은 바꾸지 않습니다" in directives
    assert "문장 끝은 '~다'로 통일합니다" in directives
    assert "번역투와 어색한 표현을 우리말답게" in directives
    assert "다듬어 줘" not in directives  # 사용자의 말투가 그대로 들어가지 않는다


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("맞춤법만 고쳐줘", "표현과 문단 구성은 바꾸지 않습니다"),
        ("번역투 없애줘, 문장만 고쳐줘", "번역투를 찾아 우리말답게"),
        ("좀 더 전문적으로 바꿔 줘", "정확한 용어를 써서"),
        ("3줄로 요약해줘", "분량을 다음에 맞춥니다: 3줄"),
        ("내용은 바꾸지 말고 맞춤법만 고쳐줘", "원문의 내용을 바꾸거나 빼지 않습니다"),
    ],
)
def test_condition_becomes_directive(instruction, expected):
    assert expected in run(instruction).prompt


def test_second_vague_expression_is_not_dropped():
    result = run("깔끔하고 자연스럽게 고쳐줘", "군더더기 없이")
    assert result.unresolved_slots == ("표현:자연스럽게",)
    assert result.revised_instruction == "깔끔하고(군더더기 없이) 자연스럽게 고쳐줘"
    assert '"자연스럽게" 해 달라는 요청을' in result.prompt


def test_free_answer_is_used_as_written():
    assert "그대로 둡니다: 둘째 문단만" in run("이 글 다듬어 줘", "둘째 문단만").prompt


def test_every_value_in_resources_has_a_directive():
    for task in catalog.tasks().values():
        for spec in task.slots:
            for value in (*spec.options, *spec.defaults.values(), "직접 쓴 값 $100"):
                assert directive(spec.name, value)
    for rule in catalog.condition_rules():
        assert directive(rule.slot, rule.value or "값")
    for item in catalog.ambiguous_expressions().values():
        slot = expression_slot(item.expression)
        assert item.expression in directive(slot, None)
        assert "직접 쓴 뜻" in directive(slot, "직접 쓴 뜻")


def test_fixed_values_are_written_as_full_sentences():
    """고정된 값이 "조건: 값" 꼴의 예비 문장으로 떨어지면 지침을 빠뜨린 것이다."""
    sentences = catalog.directives()
    for task in catalog.tasks().values():
        for spec in task.slots:
            if spec.name in ("수정 범위", "말투", "원문 유지 정도", "요약 범위", "출력 형식"):
                assert {*spec.options, *spec.defaults.values()} <= set(sentences[spec.name])
    for rule in catalog.condition_rules():
        if rule.value and rule.slot != "목적" and rule.tasks != (catalog.IMAGE,):
            assert rule.value in sentences[rule.slot]
