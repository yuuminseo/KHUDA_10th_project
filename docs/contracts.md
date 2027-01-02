# 파트 간 데이터 형식 (초안)

정의는 `src/promptfit/contracts/`에 있고, 채워진 예시는 `tests/contracts/test_contracts.py`에 있습니다. 바꾸기 전에 전원에게 공유하세요.

## 파트별로 볼 것

| 파트 | 구현하는 것 | 사용하는 것 |
| --- | --- | --- |
| 메모리 | `MemoryStore` (`search`, `save`), `TemplateStore` (`keywords`, `search`, `save`, `mark_used`) | `MemoryQuery`, `MemoryDraft`, `TemplateDraft` |
| 파이프라인 | `Pipeline` (`run`, `choose`, `resume`, `save_template`) | `MemoryStore`, `TemplateStore` |
| 평가 | | `Pipeline`, `Completed.decisions` |
| 모델 학습 | | `IntentInput` → `IntentPrediction` |

`TemplateStore`가 지켜야 할 동작은 `tests/memory/test_in_memory_templates.py`에 있습니다. 새 저장소를 `store`의 `params`에 더하면 같은 테스트로 확인할 수 있습니다.

메모리의 수정·삭제처럼 파이프라인이 쓰지 않는 기능은 메모리 파트가 자유롭게 정합니다.

## 실행 흐름

```python
result = pipeline.run(request)
if result.status == "needs_template":
    result = pipeline.choose(result, pick_one(result.templates))  # 쓰지 않으면 None
if result.status == "needs_answer":
    answers = [Answer(slot=q.slot, value=ask_user(q)) for q in result.questions]
    result = pipeline.resume(result, *answers)
if user_wants_to_save(result):
    pipeline.save_template(result, keyword)  # 갱신이면 template_id=result.template.id
```

## 답변 검사

`contracts/answer.py`의 `AnswerCheckRequest`(원본, 답변, 작업 유형, 조건)를 `check_answer`에 넣으면 `AnswerCheck`가 나옵니다. `findings`는 규칙으로 찾은 문제이고, `sentences`는 LLM이 하나씩 확인할 문장입니다.

## 정해 둔 규칙

- `mode`는 사용자가 고른 기능입니다. `generate`(글 생성)면 항상 새 글을 쓰고, `revise`(원문 수정)면 항상 고칩니다. `image`(이미지 생성)면 작업 유형이 `이미지`이고, `document_type`에는 `포스터` 같은 이미지 종류가 들어갑니다. `None`이면 지시문을 보고 정합니다.
- `task_type`은 도구가 작업을 잘못 이해했을 때 사용자가 고른 작업 유형(`교정`, `요약`, `어조 변환`)입니다. 있으면 규칙과 모델보다 우선합니다. 결과의 `task_confidence`가 1보다 작으면 화면에서 고르게 합니다.
- 원본 문서와 지시문은 `instruction` 하나에 함께 넣어도 되고, 화면에서 따로 받았다면 `document`에 나눠 넣어도 됩니다. 함께 넣으면 파이프라인이 나누며, 나눈 결과는 `result.request`에 있습니다.
- 질문은 최대 7개입니다. 첫 질문은 `question`, 나머지는 `more_questions`에 담습니다. 둘을 이은 것이 `questions`입니다.
- 어떤 질문이든 답하지 않아도 됩니다. `resume`에 넣지 않은 질문은 기본값을 쓰거나 `unresolved_slots`에 넣습니다.
- 값을 모르지만 묻지 않는 조건은 `unresolved_slots`에 넣고 화면에 빈칸으로 표시합니다.
- 선택지가 없는 질문(`options`가 빈 값)은 주제처럼 직접 입력받는 질문입니다. `example`은 입력칸에 보여줄 예시이고, `multiline`이면 여러 줄로 받습니다.
- `quote`는 그 질문을 하게 된 원본 문장입니다. `final_options`에 있는 답("맞춤법만")을 고르면 나머지 질문은 하지 않습니다.
- 슬롯 이름은 `resources/slots/`의 조건 이름과 `resources/interview.json`의 질문 이름(날짜, 장소 등)입니다. 모호한 표현의 뜻은 표현마다 `표현:깔끔하게` 같은 슬롯 하나로 다룹니다.
- 메모리, 템플릿, 기본값, LLM만 근거인 값은 `infer`입니다. `confirm`에는 요청, 원본 글, 사용자 답변 중 하나의 근거가 필요합니다.
- 모든 `confirm`과 `infer`에는 근거(`evidence`)를 남깁니다. 메모리나 템플릿이 근거면 `memory_id`로 원문을 찾을 수 있습니다.
- 사용자가 확인하지 않은 메모리(`user_confirmed=False`)는 후보로만 취급합니다.
- `NeedsTemplate`과 `NeedsAnswer`의 `task_type`은 처음에 정한 작업 유형입니다. 이어 갈 때 다시 고르지 않습니다.
- `NeedsTemplate`은 저장해 둔 템플릿을 쓸지 묻는 상태입니다. 템플릿을 고르면 질문 없이 `Completed`가 나오고, `template`에 고른 템플릿, `template_changed`에 갱신할지 물어야 하는지가 담깁니다.
- 템플릿의 `conditions`에는 다시 쓸 조건만 넣습니다. 날짜, 장소, 주제처럼 그 글에만 맞는 내용과 기본값은 넣지 않습니다.
- `document_type`은 처음에 정한 글 종류입니다. `resume`에서 다시 분류하지 않습니다.
- `use_memory=False`면 메모리와 템플릿을 검색하지도 자동으로 저장하지도 않습니다. 대화별 끄기와 "메모리 없이 보완한 방식" 평가에 함께 씁니다.

## 정할 것

1. **확인 화면에서 값 수정:** 완성된 뒤 사용자가 조건을 고치고 프롬프트를 다시 만드는 기능은 아직 `Pipeline`에 없습니다. 화면 형태가 정해지면 추가합니다.
