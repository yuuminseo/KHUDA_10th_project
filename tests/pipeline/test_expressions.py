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
        ("깔끔하게 고쳐줘", "꾸밈말과 빈말을 빼서", "꾸밈말과 빈말을 빼서 고쳐줘"),
        ("깔끔하게 고쳐줘", "표로 정리", "표로 정리해서 고쳐줘"),
        ("더 깔끔한 글로 바꿔줘", "꾸밈말과 빈말을 빼서", "더 깔끔한(꾸밈말과 빈말을 빼서) 글로 바꿔줘"),
        ("깔끔하게 고쳐줘", "내가 직접 쓴 뜻", "깔끔하게(내가 직접 쓴 뜻) 고쳐줘"),
        ("깔끔하게, 정말 깔끔하게 고쳐줘", "긴 문장을 나눠서", "긴 문장을 나눠서, 정말 긴 문장을 나눠서 고쳐줘"),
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


def _choices() -> set[str]:
    """사용자가 보는 모든 선택지: 표현의 뜻과 글 종류별 양식."""
    meanings = {m for item in catalog.ambiguous_expressions().values() for m in item.meanings}
    return meanings | {form for forms in catalog.document_forms().values() for form in forms}


# 사전이 찾지만 모호하지 않은 말. 찾은 말과 이유를 적는다. 지금은 없다.
ALLOWED_IN_DIRECTIVES: dict[str, str] = {}


def test_choices_and_directives_have_no_vague_words():
    """고른 뜻이 지시문에 들어가거나 타겟 AI에 가면, 그 안에 다시 모호한 말이 있으면 안 된다."""
    sentences = catalog.directives()["표현"]
    for choice in sorted(_choices()):
        assert not find_expressions(choice), choice
        found = {f.text for f in find_expressions(sentences[choice])} - set(ALLOWED_IN_DIRECTIVES)
        assert not found, (choice, found)


def test_directive_does_not_just_repeat_the_choice():
    sentences = catalog.directives()["표현"]
    for choice in _choices():
        assert sentences[choice].removesuffix(".") not in (f"{choice} 씁니다", f"{choice} 바꿉니다"), choice


def test_choices_are_short_and_distinct():
    for choice in _choices():
        assert len(choice) <= 17, choice
    for item in catalog.ambiguous_expressions().values():
        assert len(set(item.meanings)) == len(item.meanings) == 3, item.expression


def test_every_form_choice_has_a_directive_and_a_document_type():
    sentences = catalog.directives()["표현"]
    assert set(catalog.document_forms()) == set(catalog.document_types())
    for forms in catalog.document_forms().values():
        assert 1 <= len(forms) <= 2
        assert set(forms) <= set(sentences), forms


def test_form_choices_are_added_only_for_form_expressions():
    generic = catalog.GENERIC_FORM
    assert generic in catalog.ambiguous_expressions()["무난하게"].meanings
    # 글 종류를 알면 기본 양식 대신 그 글의 양식을 고르게 한다.
    options = catalog.expression_options("무난하게", "공지문")
    assert "공지 양식에 맞춰서" in options and generic not in options
    # 기본 양식 후보가 없는 표현은 뒤에 붙인다.
    assert catalog.expression_options("깔끔하게", "보고서")[-2:] == ("보고서 양식에 맞춰서", "개조식 보고서로")
    # 글 종류를 모르거나, 양식에 관한 표현이 아니면 그대로다.
    assert catalog.expression_options("무난하게") == catalog.ambiguous_expressions()["무난하게"].meanings
    assert catalog.expression_options("자연스럽게", "공지문") == catalog.ambiguous_expressions()["자연스럽게"].meanings


def test_form_choice_replaces_the_expression():
    assert revise("깔끔하게 고쳐줘", {"깔끔하게": "공지 양식에 맞춰서"}) == "공지 양식에 맞춰서 고쳐줘"
    # 양식에 관한 표현이 아니면 사용자가 직접 쓴 뜻처럼 괄호로 붙인다.
    assert revise("자연스럽게 고쳐줘", {"자연스럽게": "공지 양식에 맞춰서"}) == "자연스럽게(공지 양식에 맞춰서) 고쳐줘"


def test_meaning_slots_point_to_real_values():
    """뜻과 같은 조건 값은 조건 목록에 있는 조건이고, 지침이나 조건 규칙이 아는 값이어야 한다."""
    slots = {spec.name: spec for task in catalog.tasks().values() for spec in task.slots}
    directives = catalog.directives()
    for choice, link in catalog.meaning_slots().items():
        assert choice in _choices(), choice
        assert link.slot in slots, link
        known = (
            link.value in directives.get(link.slot, {})
            or link.value in slots[link.slot].options
            or any(
                rule.slot == link.slot and (rule.value == link.value or rule.pattern.fullmatch(link.value))
                for rule in catalog.condition_rules()
            )
        )
        assert known, (choice, link)
