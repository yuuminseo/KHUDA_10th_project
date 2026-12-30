"""크롬 확장 프로그램이 부르는 로컬 서버. 실행: uv run python -m promptfit.server

이 컴퓨터(127.0.0.1)에서만 열리고, 확장 프로그램이 아닌 웹페이지의 요청은 거절한다.
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pydantic import BaseModel, ValidationError

from .contracts.pipeline import Answer, NeedsAnswer, PipelineResult, PromptRequest
from .memory.in_memory import InMemoryStore
from .pipeline.refine import DEFAULT_MODEL, OllamaRefiner, RefineInput, RefinerUnavailable
from .pipeline.runner import PromptPipeline

HOST = "127.0.0.1"
PORT = 8765
MAX_BODY = 2_000_000
# 크롬은 확장 프로그램의 요청이 30초를 넘으면 끊는다. 그 전에 사전만으로 만든 결과를 돌려준다.
LLM_TIMEOUT = 25


class RunBody(BaseModel):
    request: PromptRequest
    use_llm: bool = True


class ResumeBody(BaseModel):
    pending: NeedsAnswer
    answer: Answer
    use_llm: bool = True


class PromptServer(ThreadingHTTPServer):
    # 윈도우에서는 True면 같은 포트에 서버가 두 개 켜질 수 있다.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, port: int = PORT, model: str = DEFAULT_MODEL) -> None:
        super().__init__((HOST, port), Handler)
        memory = InMemoryStore()  # 두 파이프라인이 같은 메모리를 쓴다.
        self.refiner = OllamaRefiner(model, timeout=LLM_TIMEOUT)
        self._with_llm = PromptPipeline(memory, refiner=self.refiner)
        self._without_llm = PromptPipeline(memory)

    def handle_body(self, path: str, body: bytes) -> PipelineResult:
        if path == "/run":
            run = RunBody.model_validate_json(body)
            return self._pipeline(run.use_llm).run(run.request)
        resume = ResumeBody.model_validate_json(body)
        return self._pipeline(resume.use_llm).resume(resume.pending, resume.answer)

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
        if not self._is_local() or not origin.startswith("chrome-extension://"):
            return self._reply(403, {"error": "PromptFit 확장 프로그램에서만 쓸 수 있습니다."})
        if self.path not in ("/run", "/resume"):
            return self._reply(404, {"error": "없는 주소입니다."})
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > MAX_BODY:
            return self._reply(413, {"error": "글이 너무 깁니다."})
        try:
            result = self.server.handle_body(self.path, self.rfile.read(int(length)))
        except (ValidationError, ValueError):
            return self._reply(400, {"error": "입력을 읽을 수 없습니다. 글을 확인해 주세요."})
        except Exception as error:  # 화면이 멈추지 않게 알리고, 원인은 터미널에 남긴다.
            self.log_error("처리 실패: %r", error)
            return self._reply(500, {"error": "처리 중 문제가 생겼습니다. 서버 터미널을 확인해 주세요."})
        self._reply(200, result.model_dump(mode="json"))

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


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m promptfit.server", description=__doc__)
    parser.add_argument("--llm", default=DEFAULT_MODEL, metavar="모델", help="Ollama 모델 이름")
    args = parser.parse_args()
    if not sys.stdout.isatty():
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
