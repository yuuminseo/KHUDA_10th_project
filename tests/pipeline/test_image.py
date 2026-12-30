"""이미지 생성: 종류에 맞게 묻고, 답한 것만 이미지용 프롬프트에 넣는지 확인한다."""

import re

import pytest

from promptfit.contracts.pipeline import Answer, NeedsAnswer, PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline import catalog
from promptfit.pipeline.expressions import find_expressions, revise
from promptfit.pipeline.image import EDIT, find_type
from promptfit.pipeline.runner import PromptPipeline

POSTER = {
    "넣을 글자": "겨울 음악회\n1월 20일",
    "대상": "눈 내리는 캠퍼스",
    "표현:예쁘게": "파스텔톤으로 부드럽게",
    "스타일": "부드러운 수채화",
    "용도와 비율": "벽에 붙일 인쇄물 (A4 세로)",
}


@pytest.fixture
def pipeline():
    return PromptPipeline(InMemoryStore())


def ask(pipeline, instruction, model="gpt", mode="image", **fields):
    return pipeline.run(
        PromptRequest(
            user_id="u", conversation_id="c", instruction=instruction, target_model=model, mode=mode, **fields
        )
    )


def finish(pipeline, pending, answers=None):
    if not isinstance(pending, NeedsAnswer):
        return pending
    asked = {q.slot for q in pending.questions}
    return pipeline.resume(pending, *(Answer(slot=s, value=v) for s, v in (answers or {}).items() if s in asked))


def slots(result):
    return [q.slot for q in result.questions] if isinstance(result, NeedsAnswer) else []


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("고양이 그려줘", ["대상", "배경", "스타일", "구도", "색감", "용도와 비율"]),
        ("카페에서 공부하는 대학생 그려줘 감성적으로", ["표현:감성적으로", "스타일", "구도", "용도와 비율"]),
        ("동아리 홍보 포스터 예쁘게 만들어줘", ["넣을 글자", "대상", "표현:예쁘게", "스타일", "용도와 비율"]),
        ("귀여운 너구리 이모티콘 투명 배경으로 만들어줘", ["대상", "표현:귀엽게", "스타일", "용도와 비율"]),
        ("바닷가를 달리는 자전거 16:9 수채화풍으로 그려줘", ["구도", "색감"]),
        ("이 사진 배경을 바다로 바꿔줘", ["그대로 둘 것"]),
        ("다시 그려줘 더 밝게", ["표현:밝게"]),
        ("타로카드 디자인해줘", ["대상", "배경", "스타일", "구도", "색감", "용도와 비율"]),
    ],
)
def test_questions_fit_the_image(pipeline, instruction, expected):
    assert slots(ask(pipeline, instruction)) == expected


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("커피 내리는 순서 인포그래픽 만들어줘", "인포그래픽"),
        ("화성 지도 그려줘", None),
        ("강아지 사진을 지브리풍으로 바꿔줘", EDIT),
        ("이 사진을 참고해서 캐릭터 그려줘", "캐릭터"),
    ],
)
def test_image_type(instruction, expected):
    assert find_type(instruction) == expected


@pytest.mark.parametrize(
    ("model", "order"),
    [("gpt", ["대상", "세부", "넣을 글자", "제약"]), ("gemini", ["subject", "composition_and_style", "text_in_image", "constraints"])],
)
def test_prompt_follows_the_guide(pipeline, model, order):
    done = finish(pipeline, ask(pipeline, "동아리 홍보 포스터 예쁘게 만들어줘", model), POSTER)
    assert done.issues == ()
    marks = [done.prompt.index(f"# {name}\n" if model == "gpt" else f"<{name}>") for name in order]
    assert marks == sorted(marks)
    assert '"겨울 음악회"\n"1월 20일"' in done.prompt
    assert "파스텔톤으로 부드럽게 만들어줘" in done.prompt
    assert "예쁘게" not in done.prompt and "$" not in done.prompt


@pytest.mark.parametrize("model", ["gpt", "gemini", "claude"])
def test_no_writing_rules_in_image_prompt(pipeline, model):
    prompt = finish(pipeline, ask(pipeline, "동아리 홍보 포스터 예쁘게 만들어줘", model)).prompt
    assert not re.search(r"korean_style|전문 작가|A4 1장|번역투", prompt)


def test_skipped_text_is_not_made_up(pipeline):
    done = finish(pipeline, ask(pipeline, "동아리 홍보 포스터 예쁘게 만들어줘"))
    assert "지어내지 말고 자리만 비워 둡니다: 넣을 글자" in done.prompt


def test_quoted_text_goes_into_the_image(pipeline):
    pending = ask(pipeline, '"겨울 음악회"라고 적힌 포스터 만들어줘')
    assert "넣을 글자" not in slots(pending)
    assert '\n"겨울 음악회"' in finish(pipeline, pending).prompt


def test_edit_keeps_the_rest_and_asks_for_the_file(pipeline):
    done = finish(pipeline, ask(pipeline, "이 사진 배경을 바다로 바꿔줘"))
    assert "바꾸라고 한 것 말고는 전부" in done.prompt
    assert [i.message for i in done.issues] == ["고칠 이미지를 입력창에 함께 첨부해 주세요."]


def test_claude_draws_svg_and_says_so(pipeline):
    done = finish(pipeline, ask(pipeline, "고양이 그려줘", "claude"))
    assert "SVG" in done.prompt
    assert any("Claude" in i.message for i in done.issues)


def test_meanings_are_not_shared_with_writing(pipeline):
    finish(pipeline, ask(pipeline, "포스터 깔끔하게 만들어줘"), {"표현:깔끔하게": "줄을 맞춰 가지런하게"})
    assert "표현:깔끔하게" not in slots(ask(pipeline, "로고 깔끔하게 만들어줘"))
    revise_request = ask(pipeline, "깔끔하게 고쳐줘", mode="revise", document="기온이 오르고 있다. 생산량이 줄었다.")
    assert "표현:깔끔하게" in slots(revise_request)
    finish(pipeline, revise_request, {"표현:깔끔하게": "군더더기 없이"})
    known = {d.slot: d.value for d in ask(pipeline, "엽서 깔끔하게 만들어줘").decisions}
    assert known["표현:깔끔하게"] == "줄을 맞춰 가지런하게"


def test_next_image_offers_the_last_style_first(pipeline):
    finish(pipeline, ask(pipeline, "고양이 그려줘"), {"대상": "주황색 고양이", "스타일": "입체적인 3D"})
    pending = ask(pipeline, "강아지 그려줘")
    by_slot = {q.slot: q for q in pending.questions}
    assert by_slot["스타일"].options[0] == "입체적인 3D"
    assert by_slot["대상"].options == ()


def test_wrong_mode_is_pointed_out(pipeline):
    drawing = finish(pipeline, ask(pipeline, "고양이 그림 그려줘", mode="generate"))
    assert any('"이미지 생성"' in i.message for i in drawing.issues)
    writing = finish(pipeline, ask(pipeline, "기후 변화 보고서 써줘"))
    assert any('"글 생성"' in i.message for i in writing.issues)
    caption = finish(pipeline, ask(pipeline, "포스터 문구 만들어줘", mode="generate"))
    assert not any('"이미지 생성"' in i.message for i in caption.issues)


def test_mode_is_found_without_choosing(pipeline):
    assert ask(pipeline, "고양이 그림 그려줘", mode=None).task_type == catalog.IMAGE
    assert ask(pipeline, "포스터 문구 써줘", mode=None).task_type == catalog.WRITING


def test_every_image_word_is_found_and_replaced():
    for item in catalog.ambiguous_expressions(image=True).values():
        for form in (item.expression, *item.variants):
            found = find_expressions(f"고양이 {form} 그려줘", image=True)
            assert [f.expression for f in found] == [item.expression], form
        for meaning in item.meanings:
            text = revise(f"고양이 {item.expression} 그려줘", {item.expression: meaning}, image=True)
            assert text in (f"고양이 {meaning} 그려줘", f"고양이 {meaning}해서 그려줘")
            assert meaning.endswith(("게", "로", "이", "서", "고", "럼")), meaning


def test_every_kind_of_image_has_questions():
    kinds = catalog.image_interview().kinds
    assert set(catalog.image_types()) | {"*", EDIT} == set(kinds)
    names = catalog.tasks()[catalog.IMAGE].slot_names
    assert all(slot in names for kind in kinds.values() for slot in kind.asks)
