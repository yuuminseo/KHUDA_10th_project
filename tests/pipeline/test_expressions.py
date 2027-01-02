import pytest

from promptfit.pipeline import catalog
from promptfit.pipeline.expressions import find_expressions, revise


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("깔끔하고 자연스럽게 고쳐줘", ["깔끔하게", "자연스럽게"]),
        ("좀더자연스럽게 고쳐줘", ["자연스럽게"]),
        ("더 깔끔한 느낌으로 바꿔줘", ["깔끔하게"]),
        ("있어보이게 해줘", ["있어 보이게"]),
        ("술술 읽히게 고쳐줘", ["매끄럽게"]),
        ("읽기 쉽게 고쳐줘", ["읽기 좋게"]),  # "쉽게"가 아니라 더 긴 표현
        ("퀄리티 좀 올려줘", ["완성도 있게"]),
        ("너무 딱딱하지 않게 고쳐줘", ["딱딱하지 않게"]),
        ("잘 좀 고쳐줘", ["더 좋게"]),
        ("논문 같은 문체로 바꿔줘", ["논문처럼"]),
        # 사전의 일부만 잡히던 말은 더 긴 표현으로 찾는다
        ("인상 좋게 고쳐줘", ["호감 가게"]),  # "더 좋게"가 아니라
        ("톡톡 튀게 써줘", ["발랄하게"]),  # "눈에 띄게"가 아니라
        ("속 시원하게 정리해줘", ["명쾌하게"]),
        ("광고 문구처럼 써줘", ["광고처럼"]),
        ("MZ스럽게 바꿔줘", ["요즘 말투로"]),
        ("AI 티 안 나게 다듬어줘", ["사람이 쓴 것처럼"]),
        ("축사인데 안 오글거리게 써줘", ["오글거리지 않게"]),
        ("튀지 않게 무난한 글로 써줘", ["무난하게", "무난하게"]),
        # 사전에 없는 말
        ("몽글몽글하게 고쳐줘", ["몽글몽글하게"]),
        ("대기업 인사팀처럼 바꿔줘", ["인사팀처럼"]),
        # 모호한 표현이 아닌 말
        ("아쉽게 끝나는 결말을 고쳐줘", []),
        ("간단한 인사말을 넣어줘", []),
        ("구체적인 예시를 넣어줘", []),
        ("이해할 수 있게 고쳐줘", []),
        ("전체적으로 고쳐줘", []),
        ("위처럼 고쳐줘", []),
        ("정중하게 바꿔줘", []),  # 말투 조건으로 처리한다
        ("맞춤법만 고쳐줘", []),
    ],
)
def test_find(instruction, expected):
    assert [found.expression for found in find_expressions(instruction)] == expected


@pytest.mark.parametrize(
    ("instruction", "meaning", "expected"),
    [
        ("깔끔하게 고쳐줘", "군더더기 없이", "군더더기 없이 고쳐줘"),
        ("깔끔하게 고쳐줘", "표로 정리", "표로 정리해서 고쳐줘"),
        ("더 깔끔한 글로 바꿔줘", "군더더기 없이", "더 깔끔한(군더더기 없이) 글로 바꿔줘"),
        ("깔끔하게 고쳐줘", "내가 직접 쓴 뜻", "깔끔하게(내가 직접 쓴 뜻) 고쳐줘"),
        ("깔끔하게, 정말 깔끔하게 고쳐줘", "문장을 짧게", "문장을 짧게, 정말 문장을 짧게 고쳐줘"),
    ],
)
def test_revise(instruction, meaning, expected):
    assert revise(instruction, {"깔끔하게": meaning}) == expected


def test_every_form_in_dictionary_is_found():
    for item in catalog.ambiguous_expressions().values():
        for form in (item.expression, *item.variants):
            found = find_expressions(f"이 글 {form} 고쳐줘")
            assert [f.expression for f in found] == [item.expression], form


def test_every_meaning_has_its_own_directive():
    sentences = catalog.directives()["표현"]
    for item in catalog.ambiguous_expressions().values():
        assert set(item.meanings) <= set(sentences), item.expression


def test_meaning_does_not_repeat_the_expression():
    """"매끄럽게"를 "매끄럽게 이어지게"로 풀면 모호함이 그대로 남는다."""
    for item in catalog.ambiguous_expressions().values():
        for meaning in item.meanings:
            assert item.expression[:-1] not in meaning, (item.expression, meaning)
