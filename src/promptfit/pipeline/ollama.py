"""이 컴퓨터에서 실행 중인 Ollama에 요청을 보낸다."""

import json
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_MODEL = "qwen3:4b-instruct"
URL = "http://127.0.0.1:11434"
# 연결 실패, 시간 초과, 읽을 수 없는 답. 부르는 쪽에서 함께 처리한다.
ERRORS = (OSError, ValueError, KeyError, TypeError)

_deadline: ContextVar[float | None] = ContextVar("deadline", default=None)


class LLMUnavailable(Exception):
    """LLM에 연결하지 못했거나 답을 읽을 수 없다."""


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """한 요청에서 LLM을 여러 번 불러도 모두 합쳐 이 시간을 넘지 않게 한다."""
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def chat(url: str, model: str, system: str, user: str, *, limit: int, timeout: float, **extra) -> str:
    """답변을 돌려준다. limit은 답변의 최대 토큰 수."""
    if (deadline := _deadline.get()) is not None:
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("LLM에 쓸 시간이 남지 않았습니다")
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


def select(
    url: str, model: str, system: str, user: str, choices: dict[str, list[str]], *, timeout: float
) -> dict[str, str]:
    """항목마다 정해진 보기 가운데 하나를 고르게 한다. 보기에 없는 답이 오면 LLMUnavailable을 낸다."""
    schema = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": options} for name, options in choices.items()},
        "required": list(choices),
    }
    limit = 20 + 30 * len(choices)
    try:
        answer = json.loads(chat(url, model, system, user, limit=limit, timeout=timeout, format=schema))
        chosen = {name: answer[name] for name in choices}
        if any(value not in choices[name] for name, value in chosen.items()):
            raise ValueError("보기에 없는 답입니다")
        return chosen
    except ERRORS as error:
        raise LLMUnavailable(str(error)) from error
