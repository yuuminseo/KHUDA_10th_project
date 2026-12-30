# 구조와 역할 분담

## 파이프라인

```mermaid
flowchart TD
    I[원본 문서 + 지시문이 담긴 프롬프트] --> S[문서와 지시문 분리<br/>splitting.py]
    S --> A[1. 입력 분석<br/>analysis.py]
    A --> M[(메모리 검색<br/>memory/)]
    M --> C[2. 모델 입력 구성<br/>context.py]
    C --> N[3. 의도 판단<br/>intent/]
    N --> D[4. 행동 결정<br/>decision.py]
    D -->|ASK| Q[사용자에게 질문<br/>app/]
    Q -->|답변| D
    Q -.->|선택한 의미 저장| M
    D -->|CONFIRM / INFER| L[놓친 의도 보충, 선택<br/>refine.py]
    L --> T[5. 템플릿 조립<br/>assembly.py]
    T --> V[6. 검사<br/>validation.py]
    V --> O[최적화 프롬프트]
```

## 지금 구현된 범위

규칙만으로 1~6단계가 끝까지 이어지고, 원하면 로컬 LLM을 2차로 켤 수 있습니다. 도구는 원본 문서를 직접 고치지 않습니다. 원본 문서를 담은 최적화 프롬프트를 만들고, 수정은 그 프롬프트를 받은 타겟 AI가 합니다.

| 작업 유형 | 지시 예시 | 표현이 분명할 때 묻는 조건 |
| --- | --- | --- |
| 교정 | 이 보고서 좀 자연스럽게 다듬어 줘 | 수정 범위 |
| 요약 | 이 자료 좀 정리해 줘 | 분량 |
| 어조 변환 | 좀 더 전문적으로 바꿔 줘 | 말투 |
| 작성 | 이 자료를 바탕으로 보고서 써 줘 | 주제 |

입력을 나누는 순서:

1. `원문:`, `[지시문]` 같은 이름표나, 문서를 감싼 ` ``` `가 있으면 그대로 따릅니다.
2. 없으면 맨 뒤와 맨 앞에서 "이 글 다듬어 줘" 같은 요청을 찾고, 비슷하면 맨 뒤를 고릅니다.
3. 확실하지 않으면 나누지 않고 전체를 지시문으로 봅니다. 고치는 작업인데 원본 문서가 없으면 결과에 표시합니다.

| 임시 구현 | 교체할 것 | 끼우는 곳 |
| --- | --- | --- |
| `memory/in_memory.py` (끄면 사라짐) | 메모리 파트의 저장소 | `PromptPipeline(memory=...)` |
| `pipeline/intent/rules.py` | 학습한 소형 모델 (`intent/model.py`) | `PromptPipeline(judge=...)` |
| `OllamaRefiner` (로컬 LLM) | 외부 API나 다른 모델 | `PromptPipeline(refiner=...)` |

확인 화면은 크롬 확장 프로그램(`app/extension`)이고, 로컬 서버(`promptfit/server.py`)를 통해 파이프라인을 부릅니다. 설치와 사용 방법은 [app/README.md](../app/README.md)에 있습니다.

동작 규칙:

- 모호한 표현은 사전(`lexicon/ambiguous.json`)으로 찾습니다. 사전에 없어도 "~하게 고쳐 줘"처럼 방식을 나타내는 말은 후보로 잡아 뜻을 직접 입력받습니다. 뜻이 정해지면 지시문의 그 자리를 고칩니다(`pipeline/expressions.py`).
- 2차 LLM은 사전이 처리하지 못한 말이 남았을 때만 부르고, 지침을 더할 수만 있습니다. 정해진 조건은 바꾸지 못하며, 지시에 없던 수치나 위치가 든 지침은 버립니다. LLM에 보내는 설명은 `resources/refine.md`에 있습니다.
- 지시문을 그대로 전달하지 않고, 찾아낸 조건마다 구체적인 지침 문장으로 바꿔 넣습니다. 규칙이 놓친 내용이 사라지지 않도록 표현을 고친 지시문을 참고용으로 덧붙입니다.
- 신뢰도가 0.6 이상이면 값을 쓰고, 미만이면 영향도가 높은 조건만 질문합니다. 나머지는 기본값이나 빈칸으로 둡니다.
- 지시 하나에 질문은 최대 한 번입니다. 모호한 표현의 뜻을 먼저 묻고, 그다음은 조건 목록의 순서를 따릅니다.
- 모호한 표현의 뜻은 모든 대화에서, 수정 범위나 분량 같은 조건은 같은 대화의 같은 작업 유형에서만 다시 씁니다.

기준값은 `pipeline/decision.py`, 조건·표현·템플릿은 [resources](../src/promptfit/resources/README.md)에서 바꿉니다.

## 담당 영역

| 파트 | 인원 | 폴더 |
| --- | --- | --- |
| 파이프라인 | 2 | `src/promptfit/pipeline/`, `src/promptfit/resources/` |
| 메모리 | 2 | `src/promptfit/memory/` |
| 평가 | 1 | `src/promptfit/evaluation/` |
| 공동 | 전원 | `src/promptfit/contracts/` |
| 미정 | | `app/`, `training/` |

## 의존 규칙

- `contracts`는 다른 파트를 import하지 않습니다.
- `pipeline`과 `memory`는 서로 import하지 않고 `contracts`만 사용합니다. 메모리 구현은 실행할 때 `runner`에 넘겨줍니다. 그래서 메모리가 완성되기 전에도 가짜 메모리로 파이프라인을 개발할 수 있습니다.
- `evaluation`은 `pipeline.runner`를 통해서, `app`은 `server.py`를 통해서만 파이프라인을 실행합니다.

파트 간에 주고받는 데이터 형식은 [contracts.md](contracts.md)에 있습니다.

## 정할 것

1. **애매한 작업 유형:** "정리해 줘"는 교정일 수도 요약일 수도 있습니다. 지금은 요약으로 보고 확인이 필요하다고 표시합니다. 메모리로 구분할지, 사용자에게 물을지 정해야 합니다.
2. **의도 판단 모델 학습 담당:** `training/`을 맡을 사람이 필요합니다.
