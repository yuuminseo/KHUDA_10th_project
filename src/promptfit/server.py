"""크롬 확장 프로그램이 부르는 로컬 서버. 실행: uv run python -m promptfit.server

이 컴퓨터(127.0.0.1)에서만 열리고, 확장 프로그램이 아닌 웹페이지의 요청은 거절한다.
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .contracts.answer import AnswerCheckRequest, SentenceCheck, SentenceCheckRequest
from .contracts.memory import Keyword
from .contracts.pipeline import Answer, Completed, NeedsAnswer, NeedsTemplate, PromptRequest
from .memory.in_memory import InMemoryStore, InMemoryTemplates
from .pipeline.answer_check import check_answer, closest
from .pipeline.classify import OllamaClassifier
from .pipeline.intent.choice import OllamaChooser
from .pipeline.intent.llm import OllamaIntentJudge
from .pipeline.judge import JudgeUnavailable, OllamaJudge
from .pipeline.ollama import time_limit
from .pipeline.refine import DEFAULT_MODEL, OllamaRefiner, RefineInput, RefinerUnavailable
from .pipeline.runner import PromptPipeline
from .pipeline.splitting import split_prompt

HOST = "127.0.0.1"
PORT = 8765
MAX_BODY = 2_000_000
MAX_LOG = 1_000_000
PATHS = ("/split", "/run", "/choose", "/resume", "/template", "/check", "/check/sentence")
# 크롬은 확장 프로그램의 요청이 30초를 넘으면 끊는다. 한 요청에서 LLM을 여러 번 불러도 모두 합쳐
# 이 시간을 넘지 않게 하고, 넘으면 사전과 규칙만으로 만든 결과를 돌려준다.
LLM_TIMEOUT = 25


class RunBody(BaseModel):
    request: PromptRequest
    use_llm: bool = True


class SplitBody(BaseModel):
    text: str


class SplitText(BaseModel):
    """한 덩어리로 쓴 글을 원본 문서 칸과 지시문 칸에 나눠 담을 때 쓴다."""

    document: str | None
    instruction: str


class ResumeBody(BaseModel):
    pending: NeedsAnswer
    answers: tuple[Answer, ...] = ()
    use_llm: bool = True


class ChooseBody(BaseModel):
    pending: NeedsTemplate
    template_id: str | None = None
    use_llm: bool = True


class TemplateBody(BaseModel):
    """결과를 템플릿으로 저장한다. template_id가 있으면 그 템플릿을 갱신한다."""

    completed: Completed
    keyword: Keyword
    answer: str | None = None
    template_id: str | None = None


class PromptServer(ThreadingHTTPServer):
    # 윈도우에서는 True면 같은 포트에 서버가 두 개 켜질 수 있다.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, port: int = PORT, model: str = DEFAULT_MODEL) -> None:
        super().__init__((HOST, port), Handler)
        memory, templates = InMemoryStore(), InMemoryTemplates()  # 두 파이프라인이 함께 쓴다.
        self.refiner = OllamaRefiner(model, timeout=LLM_TIMEOUT)
        self.judge = OllamaJudge(model, timeout=LLM_TIMEOUT)
        self._with_llm = PromptPipeline(
            memory,
            judge=OllamaIntentJudge(model, timeout=LLM_TIMEOUT),
            refiner=self.refiner,
            classifier=OllamaClassifier(model, timeout=LLM_TIMEOUT),
            chooser=OllamaChooser(model, timeout=LLM_TIMEOUT),
            templates=templates,
        )
        self._without_llm = PromptPipeline(memory, templates=templates)

    def handle_body(self, path: str, body: bytes) -> BaseModel:
        with time_limit(LLM_TIMEOUT):
            return self._handle(path, body)

    def _handle(self, path: str, body: bytes) -> BaseModel:
        if path == "/check":
            return check_answer(AnswerCheckRequest.model_validate_json(body))
        if path == "/check/sentence":
            # 문장마다 몇 초씩 걸리므로 화면이 한 문장씩 부르며 진행 상황을 보여준다.
            check = SentenceCheckRequest.model_validate_json(body)
            supported = self.judge.supports(check.document, check.sentence)
            return SentenceCheck(
                supported=supported,
                closest=None if supported else closest(check.document, check.sentence),
            )
        if path == "/split":
            document, instruction = split_prompt(SplitBody.model_validate_json(body).text)
            return SplitText(document=document, instruction=instruction)
        if path == "/run":
            run = RunBody.model_validate_json(body)
            return self._pipeline(run.use_llm).run(run.request)
        if path == "/choose":
            choose = ChooseBody.model_validate_json(body)
            return self._pipeline(choose.use_llm).choose(choose.pending, choose.template_id)
        if path == "/template":
            save = TemplateBody.model_validate_json(body)
            return self._without_llm.save_template(
                save.completed, save.keyword, (save.answer or "").strip() or None, save.template_id
            )
        resume = ResumeBody.model_validate_json(body)
        return self._pipeline(resume.use_llm).resume(resume.pending, *resume.answers)

    def _pipeline(self, use_llm: bool) -> PromptPipeline:
        return self._with_llm if use_llm else self._without_llm


class Handler(BaseHTTPRequestHandler):
    server: PromptServer

    def do_GET(self) -> None:
        if not self._is_local():
            return self._reply(403, {"error": "허용되지 않은 요청입니다."})
        if self.path != "/health":
            return self._reply(404, {"error": "없는 주소입니다."})
        self._reply(200, {"status": "ok"})

    def do_POST(self) -> None:
        origin = self.headers.get("Origin", "")
        length = self.headers.get("Content-Length", "")
        body = self._read_body(int(length)) if length.isdecimal() else None
        if not self._is_local() or not origin.startswith("chrome-extension://"):
            return self._reply(403, {"error": "PromptFit 확장 프로그램에서만 쓸 수 있습니다."})
        if self.path not in PATHS:
            return self._reply(404, {"error": "없는 주소입니다."})
        if body is None:
            return self._reply(413, {"error": "글이 너무 깁니다."})
        try:
            result = self.server.handle_body(self.path, body)
        except (ValidationError, ValueError):
            return self._reply(400, {"error": "입력을 읽을 수 없습니다. 글을 확인해 주세요."})
        except JudgeUnavailable:
            return self._reply(503, {"error": "로컬 LLM이 답하지 않았습니다. Ollama가 켜져 있는지 확인하고 다시 검사해 주세요."})
        except Exception as error:  # 화면이 멈추지 않게 알리고, 원인은 터미널에 남긴다.
            self.log_error("처리 실패: %r", error)
            return self._reply(500, {"error": "처리 중 문제가 생겼습니다. 서버 터미널을 확인해 주세요."})
        self._reply(200, result.model_dump(mode="json"))

    def _read_body(self, length: int) -> bytes | None:
        """너무 길면 버리고 None. 읽지 않고 답하면 연결이 끊겨 거절한 이유가 전달되지 않는다."""
        if length <= MAX_BODY:
            return self.rfile.read(length)
        left = min(length, 10 * MAX_BODY)
        while left > 0 and (chunk := self.rfile.read(min(left, 65536))):
            left -= len(chunk)
        return None

    def _is_local(self) -> bool:
        """다른 도메인을 127.0.0.1로 연결해 들어오는 요청을 막는다."""
        port = self.server.server_port
        return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")

    def _reply(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _warm_up(model: str) -> None:
    """모델은 처음 부를 때 오래 걸리므로 서버를 켤 때 미리 올려 둔다."""
    try:
        OllamaRefiner(model).refine(RefineInput("준비", "준비", ()))
        print("로컬 LLM 준비 완료")
    except RefinerUnavailable:
        print("로컬 LLM에 연결하지 못했습니다. Ollama를 켜기 전까지는 사전만 사용합니다.")


def _log_to_file() -> None:
    """창 없이(pythonw) 켜면 출력할 곳이 없어 오류가 나므로 파일에 남긴다.

    AppData는 Microsoft Store판 파이썬이 다른 폴더로 돌려 찾기 어려우므로 쓰지 않는다.
    """
    path = Path.home() / ".promptfit" / "server.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if path.exists() and path.stat().st_size < MAX_LOG else "w"
    sys.stdout = sys.stderr = path.open(mode, encoding="utf-8", buffering=1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m promptfit.server", description=__doc__)
    parser.add_argument("--llm", default=DEFAULT_MODEL, metavar="모델", help="Ollama 모델 이름")
    args = parser.parse_args()
    if sys.stdout is None:
        _log_to_file()
    elif not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        server = PromptServer(model=args.llm)
    except OSError:
        sys.exit(f"{PORT}번 포트를 쓸 수 없습니다. PromptFit 서버가 이미 켜져 있는지 확인해 주세요.")
    print(f"PromptFit 서버가 켜졌습니다: http://{HOST}:{PORT} (끄려면 Ctrl+C)", flush=True)
    threading.Thread(target=_warm_up, args=(args.llm,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("서버를 껐습니다.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
