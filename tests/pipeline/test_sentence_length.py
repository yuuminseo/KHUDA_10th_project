"""문장이 길다는 불만을 LLM 없이 규칙으로 처리하는지 확인한다."""

import pytest

from promptfit.pipeline.analysis import analyze, leftover

SHORT = {"문장 길이": "짧은 문장으로"}


@pytest.mark.parametrize(
    "instruction",
    [
        "한 문장이 너무 길어서 읽기 힘들어 고쳐줘",
        "문장이 길어 고쳐줘",
        "문장이 전체적으로 너무 긴 것 같아 다듬어줘",
        "문장 호흡이 너무 길고 고쳐줘",
        "문장들이 자꾸 늘어져 고쳐줘",
        "긴 문장이 너무 많아 다듬어줘",
        "긴 문장은 좀 나눠줘",
        "문장을 좀 짧게 고쳐줘",
        "문장 길지 않게 고쳐줘",
    ],
)
def test_long_sentences_are_handled_without_llm(instruction):
    assert SHORT.items() <= analyze(instruction, "문서").explicit_slots.items()
    assert leftover(instruction, "교정", []) == ""


@pytest.mark.parametrize(
    "instruction",
    [
        "문장이 길어도 괜찮으니까 자세하게 고쳐줘",
        "둘째 문단이 너무 길어 고쳐줘",
        "둘째 문단의 문장이 너무 길어 고쳐줘",  # 위치가 있으면 LLM이 지침으로 만든다
        "긴 문장은 그대로 두고 맞춤법만 고쳐줘",
        "문장만 다듬어줘",
        "글이 너무 길어 줄여줘",
    ],
)
def test_other_requests_are_not_read_as_long_sentences(instruction):
    assert "문장 길이" not in analyze(instruction, "문서").explicit_slots


def test_combined_with_other_complaints():
    instruction = "번역투가 심하고 문장이 너무 길어 고쳐줘"
    slots = analyze(instruction, "문서").explicit_slots
    assert leftover(instruction, "교정", []) == ""
    assert slots["중점 사항"] == "번역투"
    assert slots["문장 길이"] == "짧은 문장으로"


def test_new_text_can_ask_for_short_sentences():
    slots = analyze("동아리 홍보 글 문장은 짧게 써줘").explicit_slots
    assert slots["문장 길이"] == "짧은 문장으로"
