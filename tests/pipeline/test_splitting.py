import pytest

from promptfit.pipeline.splitting import split_prompt

DOC = (
    "기후 변화의 영향\n\n기온이 오르고 있다. 농업 생산량이 줄어든 것으로 나타났다.\n\n"
    "따라서 대책 마련이 필요하다."
)
MAIL = "안녕하세요, 교수님.\n일정 수정이 가능할까요?\n확인 부탁드립니다."
FIX = "이 글 다듬어 줘"


@pytest.mark.parametrize(
    ("text", "document", "instruction"),
    [
        (f"{DOC}\n\n{FIX}", DOC, FIX),
        (f"{DOC}\n{FIX}", DOC, FIX),
        (f"{FIX}\n\n{DOC}", DOC, FIX),
        (f"{DOC}\n\n---\n\n{FIX}", DOC, FIX),
        (f"{DOC}\r\n\r\n{FIX}", DOC, FIX),
        (f"```\n{DOC}\n```\n깔끔하게 해줘", DOC, "깔끔하게 해줘"),
        (f"원문: {DOC}\n지시: 맞춤법만 고쳐줘", DOC, "맞춤법만 고쳐줘"),
        (f"[지시문]\n{FIX}\n\n[원본 문서]\n{DOC}", DOC, FIX),
        # 여러 문장이나 여러 줄로 쓴 지시
        (f"{DOC}\n\n{FIX}. 말투는 유지해줘.", DOC, f"{FIX}. 말투는 유지해줘."),
        (f"{DOC}\n\n{FIX}\n말투는 존댓말로 해줘", DOC, f"{FIX}\n말투는 존댓말로 해줘"),
        # 말끝이 요청 같지 않은 짧은 지시
        (f"{DOC}\n\n다듬어", DOC, "다듬어"),
        (f"{DOC}\n\n말투는 존댓말로", DOC, "말투는 존댓말로"),
        # 문서 자체가 부탁하는 말로 끝나는 경우
        (f"다음 메일을 더 정중하게 바꿔줘:\n{MAIL}", MAIL, "다음 메일을 더 정중하게 바꿔줘:"),
        (f"{MAIL}\n\n좀 더 전문적으로 바꿔 줘", MAIL, "좀 더 전문적으로 바꿔 줘"),
    ],
)
def test_split(text, document, instruction):
    assert split_prompt(text) == (document, instruction)


@pytest.mark.parametrize(
    "text",
    [
        "기후 변화 보고서 깔끔하게 써줘",
        FIX,
        "내일까지 내야 합니다. 이 보고서 다듬어 주세요",
        "보고서 써줘\n주제: 기후 변화\n분량: A4 2장",
        "기후 변화 보고서야. 교수님께 낼 거야.\n깔끔하게 써줘",
        MAIL,
        DOC,
    ],
)
def test_text_without_both_parts_is_left_whole(text):
    assert split_prompt(text) == (None, text)
