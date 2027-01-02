"""TemplateStore가 지켜야 할 동작. 메모리 파트의 저장소도 stores에 더해 같은 테스트로 확인한다."""

import pytest

from promptfit.contracts.memory import TemplateDraft
from promptfit.memory.in_memory import MAX_PER_KEYWORD, InMemoryTemplates


@pytest.fixture(params=[InMemoryTemplates])
def store(request):
    return request.param()


def draft(length="3줄 이내", **fields):
    fields = {
        "user_id": "u1",
        "keyword": "수업 요약",
        "task_type": "요약",
        "instruction": "이 강의자료 요약해줘",
        "conditions": {"분량": length},
        "prompt": "프롬프트",
        **fields,
    }
    return TemplateDraft(**fields)


def test_two_frequent_and_one_recent(store):
    saved = [store.save(draft(f"{n}줄")) for n in range(5)]
    for template, times in zip(saved, (3, 2, 1, 0, 0)):
        for _ in range(times):
            store.mark_used("u1", template.id)
    newest = store.save(draft("한 문단"))
    found = store.search("u1", "수업 요약", "요약")
    assert [t.id for t in found] == [saved[0].id, saved[1].id, newest.id]
    assert [t.use_count for t in found] == [3, 2, 0]


def test_recent_one_is_not_repeated_and_short_lists_are_complete(store):
    assert store.search("u1", "수업 요약", "요약") == []
    ids = [store.save(draft(f"{n}줄")).id for n in range(3)]
    found = [t.id for t in store.search("u1", "수업 요약", "요약")]
    assert sorted(found) == sorted(ids)


def test_only_own_templates_of_the_same_task(store):
    saved = store.save(draft())
    assert store.keywords("u2", "요약") == store.keywords("u1", "교정") == []
    assert store.search("u2", "수업 요약", "요약") == store.search("u1", "수업 요약", "교정") == []
    store.mark_used("u2", saved.id)
    assert store.search("u1", "수업 요약", "요약")[0].use_count == 0
    stolen = store.save(draft(user_id="u2"), template_id=saved.id)
    assert stolen.id != saved.id


def test_document_type_must_match_unless_unknown(store):
    report = store.save(draft(document_type="보고서"))
    unknown = store.save(draft("5줄", document_type=None))
    assert {t.id for t in store.search("u1", "수업 요약", "요약", "보고서")} == {report.id, unknown.id}
    assert [t.id for t in store.search("u1", "수업 요약", "요약", "이메일")] == [unknown.id]
    assert len(store.search("u1", "수업 요약", "요약")) == 2
    assert [k.keyword for k in store.keywords("u1", "요약", "이메일")] == ["수업 요약"]
    store.save(draft(keyword="회의록", document_type="보고서"))
    assert [k.keyword for k in store.keywords("u1", "요약", "이메일")] == ["수업 요약"]


def test_old_ones_are_deleted_per_keyword(store):
    first = store.save(draft("0줄"))
    second = store.save(draft("1줄"))
    store.save(draft(keyword="회의록"))
    for n in range(2, MAX_PER_KEYWORD):
        store.save(draft(f"{n}줄"))
    store.mark_used("u1", first.id)  # 최근에 썼으므로 남는다.
    store.save(draft("새것"))
    store.mark_used("u1", second.id)  # 지워졌어도 오류가 나지 않는다.
    assert len([i for i in store._items.values() if i.keyword == "수업 요약"]) == MAX_PER_KEYWORD
    assert first.id in store._items and second.id not in store._items
    assert [k.keyword for k in store.keywords("u1", "요약")] == ["수업 요약", "회의록"]


def test_update_keeps_id_and_count(store):
    saved = store.save(draft(answer="결과문"))
    store.mark_used("u1", saved.id)
    updated = store.save(draft("한 문단"), template_id=saved.id)
    assert (updated.id, updated.use_count, updated.conditions) == (saved.id, 1, {"분량": "한 문단"})
    assert updated.answer is None  # 조건이 바뀌면 전의 결과문은 맞지 않는다.


def test_same_conditions_are_saved_once_and_keep_the_answer(store):
    saved = store.save(draft(answer="결과문"))
    again = store.save(draft(keyword="수업요약", instruction="필기 요약해줘"))
    assert (again.id, again.answer) == (saved.id, "결과문")
    assert len(store.search("u1", "수업 요약", "요약")) == 1
