"""문체 기준이 두 기능에 모두 들어가고, 글 종류나 정한 조건과 부딪히지 않는지 확인한다."""

import pytest

from promptfit.contracts.pipeline import Answer, NeedsAnswer, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "기온이 오르고 있다. 농업 생산량이 줄었다."
DIRECT = "판단을 돌려 말하지 않습니다"
SHORT_FORM = "'하였-', '되었-' 대신"
SAMPLE = "보기입니다"


def prompt(instruction, document=DOCUMENT, model="claude", **answers):
    pipeline = PromptPipeline(InMemoryStore())
    result = pipeline.run(
        PromptRequest(
            user_id="u",
            instruction=instruction,
            document=document,
            target_model=model,
            mode="revise" if document else "generate",
        )
    )
    if isinstance(result, NeedsAnswer):
        chosen = [Answer(slot=q.slot, value=answers[q.slot]) for q in result.questions if q.slot in answers]
        result = pipeline.resume(result, *chosen)
    assert result.issues == ()
    return result.prompt


@pytest.mark.parametrize("model", ["claude", "gpt", "gemini"])
@pytest.mark.parametrize(
    ("instruction", "document"), [("이 보고서 고쳐줘", DOCUMENT), ("기후 변화 보고서 써줘", None)]
)
def test_every_template_has_the_guide(model, instruction, document):
    text = prompt(instruction, document, model)
    assert DIRECT in text and SHORT_FORM in text and SAMPLE in text
    assert "$" not in text


def test_spelling_only_has_no_guide():
    assert "korean_style" not in prompt("맞춤법만 고쳐줘")
    assert "korean_style" not in prompt("이 글 다듬어줘", **{"수정 범위": "맞춤법만"})


def test_guide_does_not_fight_the_chosen_conditions():
    assert SHORT_FORM not in prompt("이 논문 다듬어줘")
    assert DIRECT not in prompt("이 글 완곡하게 고쳐줘", **{"표현:완곡하게": "단정하는 표현을 피해서"})
    assert "짧은 문장과 긴 문장을 섞습니다" not in prompt("문장 짧게 고쳐줘")
    assert "쉬운 동사" not in prompt("좀 더 전문적으로 바꿔 줘")


def test_guide_fits_the_kind_of_text():
    mail = prompt("교수님께 과제 기한 연장 부탁하는 메일 써줘", None)
    assert "바쁘신 와중에" in mail and "동아리방" in mail
    assert "광고 문구" not in mail and "원문에 이미" not in mail
    assert "광고 문구" in prompt("카페 신메뉴 홍보 인스타 글 써줘", None)
    assert "컵라면" in prompt("친구 결혼식 축사 써줘", None)
