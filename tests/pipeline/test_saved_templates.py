"""저장해 둔 템플릿을 고르고, 적용하고, 갱신하는 흐름."""

import pytest
from pydantic import TypeAdapter

from promptfit.contracts.pipeline import Action, Answer, EvidenceSource, PipelineResult, PromptRequest
from promptfit.memory.in_memory import InMemoryStore, InMemoryTemplates
from promptfit.pipeline.ollama import LLMUnavailable
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "세포는 생물의 기본 단위이다. 세포막은 물질의 이동을 조절한다."
SUMMARIZE = "이 강의자료 깔끔하게 요약해줘"


class FakeClassifier:
    def __init__(self, keyword=None, document_type=None, broken=False):
        self.answers = {"keyword": keyword, "document_type": document_type}
        self.broken = broken
        self.calls = []

    def _answer(self, name):
        self.calls.append(name)
        if self.broken:
            raise LLMUnavailable("꺼짐")
        return self.answers[name]

    def keyword(self, instruction, keywords):
        return self._answer("keyword")

    def document_type(self, instruction, document):
        return self._answer("document_type")


@pytest.fixture
def templates():
    return InMemoryTemplates()


def build(templates, **parts):
    return PromptPipeline(InMemoryStore(), templates=templates, **parts)


def request(instruction=SUMMARIZE, conversation_id="new", document=DOCUMENT, **fields):
    fields = {"user_id": "u1", "target_model": "claude", **fields}
    return PromptRequest(
        instruction=instruction, conversation_id=conversation_id, document=document, **fields
    )


def finish(pipeline, result, **values):
    answers = [Answer(slot=q.slot, value=values.get(q.slot) or q.options[0]) for q in result.questions]
    return pipeline.resume(result, *answers)


def save_summary(pipeline, answer=None):
    done = finish(pipeline, pipeline.run(request(conversation_id="old")))
    return pipeline.save_template(done, "수업 요약", answer)


def values(result):
    return {d.slot: d.value for d in result.decisions}


def test_nothing_is_saved_until_the_user_agrees(templates):
    pipeline = build(templates)
    finish(pipeline, pipeline.run(request()))
    assert templates._items == {}
    saved = save_summary(pipeline)
    # 기본값이나 원본에서 온 값은 다음 글에서 새로 정한다.
    assert saved.conditions == {"표현:깔끔하게": "문장을 짧게", "분량": "3줄 이내"}
    assert (saved.instruction, saved.document, saved.use_count) == (SUMMARIZE, DOCUMENT, 0)


def test_chosen_template_fills_conditions_without_questions(templates):
    pipeline = build(templates)
    saved = save_summary(pipeline, answer="세포는 생물의 기본 단위다.")
    # "깔끔하게"를 적지 않아도 템플릿에서 정한 뜻을 쓴다.
    offer = pipeline.run(request("이 강의자료 요약해줘", document="광합성은 빛을 쓴다."))
    assert (offer.status, offer.keyword) == ("needs_template", "수업 요약")
    done = pipeline.choose(offer, saved.id)
    assert done.status == "completed" and done.issues == ()
    assert values(done)["분량"] == "3줄 이내"
    assert "표현:깔끔하게" in values(done)
    length = next(d for d in done.decisions if d.slot == "분량")
    assert (length.action, length.evidence[0].memory_id) == (Action.INFER, saved.id)
    assert "세포는 생물의 기본 단위다." in done.prompt and "세포막" not in done.prompt
    assert '"깔끔하게"는' not in done.prompt
    assert not done.template_changed
    assert templates.search("u1", "수업 요약", "요약")[0].use_count == 1


def test_declining_runs_the_normal_pipeline(templates):
    classifier = FakeClassifier()
    pipeline = build(templates, classifier=classifier)
    save_summary(pipeline)
    offer = pipeline.run(request("이 강의자료 깔끔하게 요약해줘"))
    classifier.calls.clear()
    pending = pipeline.choose(offer)
    assert pending.status == "needs_answer"
    assert [q.slot for q in pending.questions] == ["분량", "표현:깔끔하게"]
    assert classifier.calls == ["document_type"]
    assert templates.search("u1", "수업 요약", "요약")[0].use_count == 0


def test_template_choice_skips_classification(templates):
    classifier = FakeClassifier(keyword="수업 요약")
    pipeline = build(templates, classifier=classifier)
    saved = save_summary(pipeline)
    classifier.calls.clear()
    offer = pipeline.run(request("3주차 필기 요약해줘"))
    assert pipeline.choose(offer, saved.id).status == "completed"
    assert classifier.calls == ["keyword"]


def test_current_request_beats_template_and_asks_to_update(templates):
    pipeline = build(templates)
    saved = save_summary(pipeline, answer="결과문")
    offer = pipeline.run(request("이 강의자료 5줄로 요약해줘"))
    done = pipeline.choose(offer, saved.id)
    assert values(done)["분량"] == "5줄"
    assert done.template_changed
    # 갱신하지 않으면 그대로 남는다.
    assert templates.search("u1", "수업 요약", "요약")[0].conditions == saved.conditions
    updated = pipeline.save_template(done, "수업 요약", template_id=saved.id)
    assert (updated.id, updated.use_count) == (saved.id, 1)
    assert updated.conditions == {**saved.conditions, "분량": "5줄"}


@pytest.mark.parametrize(
    ("classifier", "instruction", "offered"),
    [
        (None, "이 강의자료 요약해줘", True),
        (None, "수업 요약해줘", True),
        (None, "이 뉴스 기사 요약해줘", False),
        (None, "이거 요약해줘", False),
        (FakeClassifier(broken=True), "이 강의자료 요약해줘", True),
        (FakeClassifier(keyword="수업 요약"), "3주차 필기 요약해줘", True),
        (FakeClassifier(keyword=None), "이 강의자료 요약해줘", False),
        (None, "이 강의자료 다시 요약해줘", False),  # 앞 글을 이어 간다
        (None, "이 강의자료 다듬어줘", False),  # 작업 유형이 다르면 조건도 다르다
    ],
)
def test_when_templates_are_offered(templates, classifier, instruction, offered):
    save_summary(build(templates))
    result = build(templates, classifier=classifier).run(request(instruction))
    assert (result.status == "needs_template") == offered


def test_memory_off_or_other_user_sees_no_template(templates):
    pipeline = build(templates)
    save_summary(pipeline)
    assert pipeline.run(request(use_memory=False)).status != "needs_template"
    assert pipeline.run(request(user_id="u2")).status != "needs_template"


def test_facts_of_the_last_text_are_not_reused(templates):
    pipeline = build(templates)
    text = "동아리 회의 일정 잡는 메일 써줘"
    pending = pipeline.run(request(text, "old", None, mode="generate"))
    done = finish(pipeline, pending, 날짜="1월 15일", 시간="오후 3시", **{"보내는 사람": "김하늘"})
    saved = pipeline.save_template(done, "동아리 메일")
    assert set(saved.conditions) == {"타겟", "분위기", "분량"}
    again = pipeline.choose(pipeline.run(request(text, "new", None, mode="generate")), saved.id)
    assert "1월 15일" not in again.prompt
    assert {"날짜", "시간", "장소"} <= set(again.unresolved_slots)
    assert "[날짜]" in again.prompt


def test_followup_keeps_using_the_chosen_template(templates):
    pipeline = build(templates)
    saved = save_summary(pipeline)
    pipeline.choose(pipeline.run(request()), saved.id)
    followup = pipeline.run(request("다시 요약해줘"))
    assert (followup.status, values(followup)["분량"]) == ("completed", "3줄 이내")


def test_image_template_keeps_the_look_only(templates):
    pipeline = build(templates)
    fields = {"document": None, "mode": "image", "target_model": "gpt"}
    text = "동아리 홍보 포스터 예쁘게 만들어줘"
    pending = pipeline.run(request(text, "old", **fields))
    done = pipeline.resume(
        pending, *(Answer(slot=q.slot, value=q.options[0] if q.options else "신입 모집") for q in pending.questions)
    )
    saved = pipeline.save_template(done, "동아리 포스터", "답변")
    assert saved.conditions and not {"넣을 글자", "대상"} & set(saved.conditions)
    again = pipeline.choose(pipeline.run(request(text, "new", **fields)), saved.id)
    assert again.status == "completed" and "신입 모집" not in again.prompt
    assert values(again).items() >= saved.conditions.items()


@pytest.mark.parametrize("target", ["claude", "gpt", "gemini"])
@pytest.mark.parametrize("mode", ["generate", "revise"])
def test_result_text_is_used_as_an_example(templates, target, mode):
    pipeline = build(templates)
    instruction, document = ("동아리 홍보 글 써줘", None) if mode == "generate" else ("강의자료 요약해줘", DOCUMENT)
    fields = {"document": document, "mode": mode, "target_model": target}
    first = finish_any(pipeline, pipeline.run(request(instruction, "old", **fields)))
    assert "previous_result" not in first.prompt
    long_answer = "전에 쓴 문장입니다. " * 300
    saved = pipeline.save_template(first, "내 글", long_answer)
    prompt = pipeline.choose(pipeline.run(request(instruction, "new", **fields)), saved.id).prompt
    example = prompt.partition("$")[0].partition("<previous_result>")[2].partition("</previous_result>")[0]
    assert "전에 쓴 문장입니다." in example and len(example) < 2200
    assert example.rstrip().endswith("문장입니다.\n(뒷부분 생략)")


def finish_any(pipeline, result):
    if result.status != "needs_answer":
        return result
    return pipeline.resume(
        result, *(Answer(slot=q.slot, value=q.options[0] if q.options else "내용") for q in result.questions)
    )


def test_unknown_template_id_is_rejected_and_offer_survives_json(templates):
    pipeline = build(templates)
    save_summary(pipeline)
    offer = pipeline.run(request())
    adapter = TypeAdapter(PipelineResult)
    assert adapter.validate_json(adapter.dump_json(offer)) == offer
    with pytest.raises(ValueError):
        pipeline.choose(offer, "없는 템플릿")


def test_classified_type_is_kept_after_questions(templates):
    classifier = FakeClassifier(document_type="이메일")
    pipeline = build(templates, classifier=classifier)
    pending = pipeline.run(request("회사에 결석 알리는 글 써줘", document=None))
    assert pending.document_type == "이메일"
    done = pipeline.resume(pending)
    assert done.document_type == "이메일" and "한국어 이메일 작성" in done.prompt
    assert classifier.calls == ["document_type"]


def test_dictionary_type_needs_no_llm(templates):
    classifier = FakeClassifier(document_type="편지")
    pipeline = build(templates, classifier=classifier)
    assert pipeline.run(request("기후 변화 보고서 써줘", document=None)).document_type == "보고서"
    assert classifier.calls == []


def test_classifier_failure_falls_back(templates):
    broken = build(templates, classifier=FakeClassifier(broken=True))
    assert broken.run(request()) == build(None).run(request())


def test_template_evidence_is_not_saved_as_default(templates):
    pipeline = build(templates)
    saved = save_summary(pipeline)
    done = pipeline.choose(pipeline.run(request()), saved.id)
    sources = {d.slot: d.evidence[0].source for d in done.decisions}
    assert sources["분량"] is EvidenceSource.MEMORY and sources["출력 형식"] is EvidenceSource.DEFAULT
