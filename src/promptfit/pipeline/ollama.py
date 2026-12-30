"""이 컴퓨터에서 실행 중인 Ollama에 요청을 보낸다."""

import json
import urllib.request

DEFAULT_MODEL = "qwen3:4b-instruct"
URL = "http://127.0.0.1:11434"
# 연결 실패, 시간 초과, 읽을 수 없는 답. 부르는 쪽에서 함께 처리한다.
ERRORS = (OSError, ValueError, KeyError, TypeError)


def chat(url: str, model: str, system: str, user: str, *, limit: int, timeout: float, **extra) -> str:
    """답변을 돌려준다. limit은 답변의 최대 토큰 수."""
    body = {
        "model": model,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": limit},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        **extra,
    }
    request = urllib.request.Request(
        f"{url}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # 회사나 학교의 프록시 설정이 있어도 이 컴퓨터로 바로 연결한다.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)["message"]["content"]
