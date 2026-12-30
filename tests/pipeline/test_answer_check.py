"""답변 검사가 바뀐 숫자, 분량, 문장 끝을 찾고 멀쩡한 답변은 그대로 두는지 확인한다."""

import pytest

from promptfit.contracts.answer import AnswerCheckRequest
from promptfit.pipeline.answer_check import check_answer, closest, excerpt

DOCUMENT = (
    "학교 카페 세 곳을 조사했다. 하루에 버려지는 컵은 900개이고, 컵값은 350만 원이다.\n\n"
    "할인을 아는 학생은 27%뿐이다."
)


def check(answer, document=DOCUMENT, task_type="교정", **conditions):
    return check_answer(
        AnswerCheckRequest(
            document=document, answer=answer, task_type=task_type, conditions=conditions
        )
    )


def messages(*args, **kwargs):
    return [finding.message for finding in check(*args, **kwargs).findings]


def test_same_content_has_no_findings():
    # 숫자를 다르게 적거나 목록 번호를 붙인 것은 문제가 아니다.
    answer = (
        "1. 학교 카페 3곳을 조사했다.\n2. 매일 컵 **900개**가 버려지고, 컵값은 3,500,000원이다.\n"
        "3. 할인을 아는 학생은 27%에 그친다."
    )
    assert messages(answer, 분량="원문과 비슷하게", 말투="원문의 말투 유지") == []


def test_changed_number_is_found_with_its_sentence():
    result = check("학교 카페 세 곳을 조사했다. 컵은 90이나 버려지고 350만 원이 든다. 27%만 안다.")
    assert [f.message for f in result.findings] == [
        "원본에 없는 숫자가 있습니다: 90",
        "원본의 숫자가 답변에 없습니다: 900개",
    ]
    assert result.findings[0].sentences == ("컵은 90이나 버려지고 350만 원이 든다.",)


def test_summary_may_leave_numbers_out_but_not_add():
    assert messages("컵이 많이 버려진다.", task_type="요약") == []
    assert messages("컵이 800개 버려진다.", task_type="요약") == ["원본에 없는 숫자가 있습니다: 800개"]


@pytest.mark.parametrize(
    ("condition", "answer", "ok"),
    [
        ("원문의 절반 정도", "가" * 50, True),
        ("원문의 절반 정도", "가" * 90, False),
        ("원문보다 짧게", "가" * 120, False),
        ("3줄 이내", "가\n나\n다", True),
        ("3줄 이내", "가\n나\n다\n라", False),
        ("한 문단", "가\n\n나", False),
        ("50자 이내", "가" * 51, False),
        ("50자", "가" * 55, True),
        ("1,000자 이상", "가" * 50, False),
        ("A4 1장", "가" * 50, True),  # 글자로 셀 수 없는 분량은 검사하지 않는다
    ],
)
def test_length(condition, answer, ok):
    assert (messages(answer, "나" * 100, 분량=condition) == []) is ok


@pytest.mark.parametrize(
    ("condition", "answer", "wrong"),
    [
        ("~습니다 체", "비가 옵니다. 우산이 없다.", ("우산이 없다.",)),
        ("~다 체", "비가 온다. 우산이 없어요.", ("우산이 없어요.",)),
        ("해요체", "비가 와요. 우산이 없습니다.", ("우산이 없습니다.",)),
        ("존댓말", "비가 와요. 우산이 없습니다.", ()),
        ("원문의 말투 유지", "비가 온다. 우산이 없습니다.", ("우산이 없습니다.",)),
        ("부드럽게", "비가 온다. 우산이 없습니다.", ()),
        ("~습니다 체", "날씨 보고\n비가 옵니다.", ()),  # 제목
    ],
)
def test_sentence_endings(condition, answer, wrong):
    findings = check(answer, "눈이 온다. 바람이 분다.", 말투=condition).findings
    assert (findings[0].sentences if findings else ()) == wrong


def test_only_changed_sentences_go_to_the_judge():
    answer = "## 결과\n\n할인을 아는 학생은 27%뿐이다. 학생들은 모두 만족했습니다."
    assert check(answer).sentences == ("학생들은 모두 만족했습니다.",)
    # 새 글을 쓸 때는 원본에 없는 내용이 들어가는 것이 당연하다.
    assert check(answer, task_type="작성").sentences == ()


def test_long_document_is_cut_to_the_related_part():
    filler = [f"{i}번째 안내 문장은 도서관 자리와 관련이 없다." for i in range(200)]
    document = "\n".join([*filler[:100], "환불은 영수증이 있어야 가능하다.", *filler[100:]])
    part = excerpt(document, "영수증이 있으면 환불할 수 있습니다.")
    assert "환불은 영수증이" in part
    assert len(part) < 600
    assert excerpt(DOCUMENT, "컵") == DOCUMENT


def test_closest_sentence():
    assert closest(DOCUMENT, "할인을 아는 학생이 많다.") == "할인을 아는 학생은 27%뿐이다."
    assert closest(DOCUMENT, "진료 확인서를 첨부합니다.") is None
