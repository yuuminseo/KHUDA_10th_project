import json
import sys
import threading
import urllib.error
import urllib.request

import pytest

from promptfit.pipeline.judge import JudgeUnavailable
from promptfit import server as server_module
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
        server, "/resume", {"pending": pending, "answers": [answer], "use_llm": False}
    )
    assert (status, done["status"]) == (200, "completed")
    assert "지구 평균 기온은" in done["prompt"]
    # 한 번 정한 뜻은 다시 묻지 않고 메모리에서 가져온다.
    again = call(server, "/run", run_body())[1]
    assert {d["slot"]: d["evidence"] for d in again["decisions"]}[answer["slot"]][0]["source"] == "memory"


def test_split_fills_the_two_boxes(server):
    status, result = call(server, "/split", {"text": TEXT})
    assert (status, result["instruction"]) == (200, "이 보고서 좀 깔끔하게 다듬어 줘")
    assert result["document"].endswith("오르고 있다.")
    assert call(server, "/split", {"text": "메일 써줘"})[1]["document"] is None


def test_several_answers_at_once(server):
    draft = (
        "도서관 자리 조사\n\n솔직히 나도 자리가 없어서 그냥 나온 적 있음. 자리는 다 합쳐서 420석이다.\n\n"
        "짐만 있는 자리가 97석, 앉은 사람은 281명, 돌아간 적 있다는 사람은 68%였다."
    )
    pending = call(server, "/run", run_body(f"{draft}\n\n교수님께 제출할 보고서인데 문단 구성까지 고쳐줘"))[1]
    asked = [q["slot"] for q in [pending["question"], *pending["more_questions"]]]
    assert {"제출 조건", "개인 경험"} <= set(asked)
    answers = [{"slot": "제출 조건", "value": "700자 이내"}, {"slot": "개인 경험", "value": "빼기"}]
    status, done = call(server, "/resume", {"pending": pending, "answers": answers, "use_llm": False})
    assert (status, done["status"]) == (200, "completed")
    assert "700자 이내" in done["prompt"] and "개인 경험과 감상은 뺍니다" in done["prompt"]


def test_only_the_extension_can_post(server):
    assert call(server, "/run", run_body(), Origin="https://example.com")[0] == 403
    assert call(server, "/run", run_body(), Host="example.com")[0] == 403
    assert call(server, "/health", Host="example.com")[0] == 403
    assert call(server, "/health") == (200, {"status": "ok"})


def test_bad_input_is_reported(server):
    assert call(server, "/run", run_body(""))[0] == 400
    assert call(server, "/run", {})[0] == 400
    assert call(server, "/unknown", {})[0] == 404
    assert call(server, "/run", run_body("가" * 1_000_000))[0] == 413


def test_answer_check(server):
    body = {"document": "컵이 900개 버려진다.", "answer": "컵이 90개 버려진다."}
    status, result = call(server, "/check", body)
    assert (status, len(result["findings"])) == (200, 2)
    assert result["sentences"] == ["컵이 90개 버려진다."]
    assert call(server, "/check", {"document": "글", "answer": ""})[0] == 400


def test_sentence_check(server):
    class Judge:
        def supports(self, document, sentence):
            if sentence == "오류":
                raise JudgeUnavailable("꺼짐")
            return sentence in document

    server.judge = Judge()
    document = "컵이 900개 버려진다."
    good = call(server, "/check/sentence", {"document": document, "sentence": document})
    assert good == (200, {"supported": True, "closest": None})
    bad = call(server, "/check/sentence", {"document": document, "sentence": "컵이 90개 버려진다."})
    assert bad == (200, {"supported": False, "closest": document})
    assert call(server, "/check/sentence", {"document": document, "sentence": "오류"})[0] == 503


def test_save_then_choose_a_template(server):
    answers = lambda pending: [
        {"slot": q["slot"], "value": q["options"][0]}
        for q in (pending["question"], *pending["more_questions"])
    ]
    pending = call(server, "/run", run_body())[1]
    resume = {"pending": pending, "answers": answers(pending), "use_llm": False}
    done = call(server, "/resume", resume)[1]
    status, saved = call(server, "/template", {"completed": done, "keyword": " 내 보고서 "})
    assert (status, saved["keyword"], saved["answer"]) == (200, "내 보고서", None)
    # 답변을 받은 뒤 같은 템플릿에 결과문을 더한다.
    body = {"completed": done, "keyword": "내 보고서", "answer": "고친 글", "template_id": saved["id"]}
    assert call(server, "/template", body)[1]["id"] == saved["id"]
    assert call(server, "/template", {"completed": done, "keyword": " "})[0] == 400

    offer = call(server, "/run", run_body())[1]
    assert (offer["status"], len(offer["templates"])) == ("needs_template", 1)
    chosen = {"pending": offer, "template_id": saved["id"], "use_llm": False}
    again = call(server, "/choose", chosen)[1]
    assert again["status"] == "completed" and "고친 글" not in again["prompt"]
    declined = call(server, "/choose", {**chosen, "template_id": None})[1]
    assert declined["status"] in ("needs_answer", "completed") and declined.get("template") is None
    assert call(server, "/choose", {**chosen, "template_id": "x"})[0] == 400


def test_messages_go_to_a_file_without_a_window(monkeypatch, tmp_path):
    """pythonw로 켜면 sys.stdout과 sys.stderr가 None이다."""
    monkeypatch.setattr(server_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["promptfit.server"])
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    def port_in_use(**kwargs):
        print("준비", file=sys.stderr)
        raise OSError

    monkeypatch.setattr(server_module, "PromptServer", port_in_use)
    with pytest.raises(SystemExit):
        server_module.main()
    sys.stdout.close()
    assert "준비" in (tmp_path / ".promptfit" / "server.log").read_text(encoding="utf-8")
