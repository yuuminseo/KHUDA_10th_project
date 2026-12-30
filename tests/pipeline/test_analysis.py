import pytest

from promptfit.pipeline.analysis import analyze


@pytest.mark.parametrize(
    ("instruction", "slot", "expected"),
    [
        ("A4 2장으로 써줘", "분량", "A4 2장"),
        ("A4 2~3장 이내로 써줘", "분량", "A4 2~3장 이내"),
        ("1,000자 이내로 써줘", "분량", "1,000자 이내"),
        pytest.param(
            "제3자 입장에서 써줘",
            "분량",
            None,
            marks=pytest.mark.xfail(reason="규칙만으로는 글자 수와 구분하지 못한다", strict=True),
        ),
        ("교수님께 제출할 보고서", "타겟", "교수님"),
        ("신입사원을 대상으로 써줘", "타겟", "신입사원"),
        ("청소년에게 미치는 영향에 대한 보고서", "타겟", None),
        ("과제로 낼 보고서", "목적", "과제 제출"),
        ("경영학 과제 보고서 써줘", "목적", "과제 제출"),
        ("동아리 홍보 글 써줘", "목적", "홍보"),
        ("신입생 대상 홍보 글", "타겟", "신입생"),
        ("교수님한테 결석 사유 메일 써야 돼", "타겟", "교수님"),
        ("반말로 쓰지 말고 존댓말로 써줘", "말투", "존댓말"),
        ("경영학 과제 보고서인데 ESG 경영 사례를 주제로 써줘", "주제", "ESG 경영 사례"),
        ("국가의 과제에 대한 보고서", "목적", None),
        ("표로 정리해줘", "출력 형식", "표"),
        ("발표로 쓸 글", "출력 형식", None),
        ("표로 하지 말고 써줘", "출력 형식", None),
        ("서론, 본론, 결론으로 써줘", "구성", "서론, 본론, 결론"),
        ("~습니다 체로 써줘", "말투", "~습니다 체"),
        ("금요일까지 내야 해", "기한", "금요일"),
        ("기후 변화에 대한 보고서 써줘", "주제", "기후 변화"),
        ("교수님께 제출할 기후 변화에 대한 보고서", "주제", "기후 변화"),
        ("A4 2장으로 진로 탐색에 대해 써줘", "주제", "진로 탐색"),
        ("AI와 함께 일하는 법에 대한 글", "주제", "AI와 함께 일하는 법"),
        ("스마트폰 사용 실태에 대한 보고서", "주제", "스마트폰 사용 실태"),
        ("회사에 대한민국 지도를 넣어줘", "주제", None),
    ],
)
def test_conditions(instruction, slot, expected):
    assert analyze(instruction).explicit_slots.get(slot) == expected


def test_last_document_name_wins():
    assert analyze("논문을 바탕으로 보고서 써줘").document_type == "보고서"


def test_expressions_use_dictionary_form_in_order():
    assert analyze("자세하고 깔끔한 글을 상세히 써줘").expressions == ("자세하게", "깔끔하게")


@pytest.mark.parametrize(
    ("document", "tone"),
    [
        ("분석하였다. 확인했다.", "~다 체"),
        ("분석했습니다. 확인합니다.", "~습니다 체"),
        ("해 봤어요. 좋아요!", "~해요 체"),
        ("제목만 있는 글", None),
    ],
)
def test_document_tone(document, tone):
    assert analyze("써줘", document).document_tone == tone
