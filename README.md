# PromptFit

사용자 메모리를 바탕으로 모호한 요청에서 **추론할 정보**와 **직접 질문할 정보**를 구분해, 원본 문서를 고치거나, 새 글을 쓰거나, 이미지를 만드는 프롬프트로 바꿔 주는 도구입니다. "자연스럽게", "예쁘게"처럼 대충 말해도 의도한 결과가 나오게 하며, AI 사용이 익숙하지 않은 사용자를 대상으로 합니다. (KHUDA 10기 프로젝트)

## 폴더 구조

```text
src/promptfit/
├── contracts/     파트 간 데이터 형식과 인터페이스 (공동)
├── pipeline/      요청 → 최적화 프롬프트 6단계 (파이프라인 파트)
├── memory/        사용자 메모리 저장과 검색 (메모리 파트)
├── evaluation/    비교 실험과 지표 (평가 파트)
└── resources/     표현 사전, 조건 목록, AI별 템플릿
app/               확인 화면
training/          의도 판단 모델 학습
data/              데이터 (커밋되지 않음)
tests/             파트별 테스트
docs/              설계 문서
```

파이프라인 흐름, 담당 영역, 의존 규칙은 [docs/architecture.md](docs/architecture.md)에 있습니다.

## 시작하기

Python 3.11 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
git clone https://github.com/yuuminseo/KHUDA_10th_project.git
cd KHUDA_10th_project
uv sync
uv run python -m pytest
```

Claude, ChatGPT, Gemini 웹사이트에서 쓰는 크롬 확장 프로그램은 [app/README.md](app/README.md)를 따라 설치합니다.

터미널에서도 직접 써 볼 수 있습니다.

```bash
uv run python -m promptfit --target claude
```

원본 문서와 지시문을 한 번에 붙여넣고, 다음 줄에 `끝`을 입력합니다.

```text
기후 변화의 영향

지구 평균 기온은 계속 오르고 있다. ...

이 보고서 좀 자연스럽게 다듬어 줘
끝
```

`--target`은 `gpt`, `claude`, `gemini` 중 하나입니다. `--mode generate`는 지시문만으로 새 글을 쓰는 프롬프트를, `--mode revise`는 원본 문서를 고치는 프롬프트를, `--mode image`는 이미지를 만드는 프롬프트를 만듭니다. 없으면 지시문을 보고 정합니다. 문서가 길면 `--document 파일경로`로 따로 넣고 지시문만 입력할 수 있습니다. `--no-memory`는 메모리를 끕니다.

결과가 나오면 키워드를 붙여 템플릿으로 저장할 수 있고, 비슷한 요청을 하면 저장한 템플릿을 고를 수 있습니다. 지금은 임시 저장소라 프로그램을 끄면 사라집니다.

### 로컬 LLM 쓰기 (선택)

애매한 작업 유형 판단("결론만 뽑아줘" 등), 글 종류 분류, 새 글에서 질문할지 추론할지의 판단, 사전이 놓친 의도("둘째 문단이 너무 길어" 등)의 보충에 이 컴퓨터에서 도는 LLM을 쓸 수 있습니다. [Ollama](https://ollama.com/)를 설치하고 모델을 한 번 받아 둡니다.

```bash
ollama pull qwen3:4b-instruct
uv run python -m promptfit --target claude --llm
```

다른 모델은 `--llm 모델이름`으로 바꿉니다. 원본 문서는 글 종류를 분류할 때 앞부분 600자, 확장 프로그램의 답변 검사에서 관련 부분만 이 컴퓨터의 LLM에 보냅니다. 연결되지 않으면 사전과 규칙으로 만든 결과만 씁니다.
