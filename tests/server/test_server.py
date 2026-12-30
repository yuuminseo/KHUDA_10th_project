import json
import threading
import urllib.error
import urllib.request

import pytest

from promptfit.server import PromptServer

EXTENSION = "chrome-extension://abcdefghijklmnop"
TEXT = "기후 변화의 영향\n\n지구 평균 기온은 계속 오르고 있다.\n\n이 보고서 좀 깔끔하게 다듬어 줘"


@pytest.fixture
def server():
    server = PromptServer(port=0)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, path, data=None, **headers):
    body = None if data is None else json.dumps(data).encode()
    url = f"http://127.0.0.1:{server.server_port}{path}"
    request = urllib.request.Request(url, body, {"Origin": EXTENSION, **headers})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def run_body(text=TEXT):
    request = {"user_id": "u", "instruction": text, "target_model": "claude", "conversation_id": "c"}
    return {"request": request, "use_llm": False}


def test_question_then_prompt_then_memory(server):
    status, pending = call(server, "/run", run_body())
    assert (status, pending["status"]) == (200, "needs_answer")
    answer = {"slot": pending["question"]["slot"], "value": pending["question"]["options"][0]}
    status, done = call(
        server, "/resume", {"pending": pending, "answer": answer, "use_llm": False}
    )
    assert (status, done["status"]) == (200, "completed")
    assert "지구 평균 기온은" in done["prompt"]
    # 한 번 정한 뜻은 다시 묻지 않고 메모리에서 가져온다.
    again = call(server, "/run", run_body())[1]
    assert {d["slot"]: d["evidence"] for d in again["decisions"]}[answer["slot"]][0]["source"] == "memory"


def test_only_the_extension_can_post(server):
    assert call(server, "/run", run_body(), Origin="https://example.com")[0] == 403
    assert call(server, "/run", run_body(), Host="example.com")[0] == 403
    assert call(server, "/health", Host="example.com")[0] == 403
    assert call(server, "/health") == (200, {"status": "ok"})


def test_bad_input_is_reported(server):
    assert call(server, "/run", run_body(""))[0] == 400
    assert call(server, "/run", {})[0] == 400
    assert call(server, "/unknown", {})[0] == 404
