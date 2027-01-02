"""LLM 단계가 사용자가 정한 조건을 지키고, 실패해도 결과가 나오는지 확인한다."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from promptfit.contracts.pipeline import PromptRequest
from promptfit.memory.in_memory import InMemoryStore
from promptfit.pipeline.analysis import leftover
from promptfit.pipeline.refine import OllamaRefiner, RefinerUnavailable
from promptfit.pipeline.runner import PromptPipeline

DOCUMENT = "비밀 문서 본문입니다. 기온이 오르고 있습니다."
SHORTEN = "둘째 문단을 핵심만 남기고 짧게 줄입니다."


class FakeRefiner:
    def __init__(self, *output):
        self.output = output
        self.seen = None

    def refine(self, refine_input):
        self.seen = refine_input
        return self.output


class BrokenRefiner:
    def refine(self, refine_input):
        raise RefinerUnavailable("연결 실패")


def run(refiner, instruction="문장만 고쳐줘. 둘째 문단이 너무 길어"):
    return PromptPipeline(InMemoryStore(), refiner=refiner).run(
        PromptRequest(
            user_id="u1", instruction=instruction, document=DOCUMENT, target_model="claude"
        )
    )


def test_missed_intent_is_added_after_dictionary_directives():
    result = run(FakeRefiner(SHORTEN))
    assert result.llm_directives == (SHORTEN,)
    assert f"- {SHORTEN}" in result.prompt
    assert run(None).decisions == result.decisions  # 정해진 조건은 그대로다
    assert result.issues == ()


@pytest.mark.parametrize(
    "line",
    [
        "전체 분량을 500자로 맞춥니다.",  # 지시에 없던 수치
        "마지막 문단을 짧게 줄입니다.",  # 지시에 없던 위치
        "겹치는 내용을 새로운 사례로 바꿉니다.",  # 원문에 없는 내용
        "'너무 길어'라는 표현을 찾아 바꿉니다.",  # 사용자의 말을 문서로 착각
        "语气를 부드럽게 고칩니다.",
        "짧게",
        "문장을 고칩니다. 다시 읽고 고칩니다.",
        "맞춤법, 띄어쓰기, 문장 부호만 고치고 표현과 문단 구성은 바꾸지 않습니다" * 2 + ".",
        "원문의 사실, 수치, 주장은 그대로 유지하되 표현은 새로 써도 됩니다.",  # 이미 있는 지침
    ],
)
def test_unreliable_lines_are_rejected(line):
    assert run(FakeRefiner(line)).llm_directives == ()


@pytest.mark.parametrize(
    "instruction",
    ["맞춤법만 고쳐줘", "맞춤법이랑 띄어쓰기만 봐 주세요", "문장만 고쳐줘. 번역투 없애줘", "3줄로 요약해줘", "이 글 맞춤법 좀 고쳐 주세요", "문장만 다듬어 줘"],
)
def test_llm_is_not_called_when_dictionary_covers_everything(instruction):
    refiner = FakeRefiner(SHORTEN)
    assert run(refiner, instruction).llm_directives == ()
    assert refiner.seen is None


@pytest.mark.parametrize(
    ("instruction", "known", "expected"),
    [
        ("깔끔하게 고쳐줘", ["깔끔하게"], ""),
        ("이 강의자료 요약해줘", [], ""),
        ("깔끔하고 자연스럽게 고쳐줘", ["깔끔하게"], "자연스럽게"),
        ("글이 좀 밋밋해 살려줘", [], "글이 밋밋해 살려"),
        ("맞춤법만 고쳐줘. 둘째 문단이 너무 길어", [], "둘째 문단이 너무 길어"),
    ],
)
def test_leftover(instruction, known, expected):
    assert leftover(instruction, "교정", known) == expected


def test_length_default_is_not_used_when_text_is_too_long():
    assert "분량" not in {d.slot for d in run(None).decisions}
    assert "분량" in {d.slot for d in run(None, "맞춤법만 고쳐줘").decisions}


@pytest.mark.parametrize("count", ["세 문장으로", "두 개의 짧은 문장으로"])
def test_invented_count_is_removed(count):
    result = run(FakeRefiner(f"둘째 문단을 {count} 나눕니다."))
    assert result.llm_directives == ("둘째 문단을 짧은 문장으로 나눕니다.",)


def test_stray_marks_after_sentence_are_removed():
    assert run(FakeRefiner(f"{SHORTEN}', ")).llm_directives == (SHORTEN,)


def test_document_is_not_sent_to_llm():
    refiner = FakeRefiner()
    run(refiner)
    assert "비밀" not in repr(refiner.seen)


def test_falls_back_to_dictionary_when_llm_fails():
    result = run(BrokenRefiner())
    assert result.llm_directives == ()
    assert result.prompt == run(None).prompt
    assert any("LLM" in issue.message for issue in result.issues)


@pytest.fixture
def ollama():
    """Ollama의 응답 형식을 흉내 내는 서버. (주소, 받은 요청, 보낼 답)"""
    received, reply = [], {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"message": {"content": reply["content"]}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received, reply
    server.shutdown()
    server.server_close()


def test_ollama_request_and_answer(ollama):
    url, received, reply = ollama
    reply["content"] = json.dumps({"directives": [SHORTEN]})
    assert run(OllamaRefiner(url=url)).llm_directives == (SHORTEN,)
    assert "둘째 문단이 너무 길어" in received[0]["messages"][1]["content"]


def test_unreadable_answer_and_closed_server_fall_back(ollama):
    url, _, reply = ollama
    for reply["content"] in ("JSON이 아닌 답", "{}", '{"directives": [1]}'):
        assert run(OllamaRefiner(url=url)).issues
    assert run(OllamaRefiner(url="http://127.0.0.1:9", timeout=1)).issues
