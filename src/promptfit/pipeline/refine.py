"""5단계의 2차 처리. 사전이 놓친 의도를 로컬 LLM이 지침으로 보충한다.

사전이 처리하지 못한 말이 남았을 때만 부르고, LLM은 지침을 더할 수만 있다. 정해진 조건은 바꾸지 못한다.
원본 문서는 보내지 않는다. LLM을 쓸 수 없으면 1차 결과를 그대로 쓴다.
"""

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from . import catalog

DEFAULT_MODEL = "qwen3:4b-instruct"

_MAX_ADDED = 1  # 4B 모델은 둘째 문장부터 이미 있는 조건을 되풀이하거나 지어낸다.
_MAX_LENGTH = 80
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")  # 작은 모델이 섞어 쓰는 한자와 일본어

# 문서의 특정 위치나 독자. 지시에 없는데 LLM이 쓰면 지어낸 것이다.
_PLACE = re.compile(
    r"(?:첫|둘|셋|넷|마지막|[가-힣\d]+\s?번째)째?\s*(?:문단|문장|줄)"
    r"|도입|서론|본론|결론|제목|교수|독자"
)
_COUNT = re.compile(r"(?:두|세|네|다섯)\s*(?:개의?\s*(?:짧은\s*)?)?(문장|문단)으로")
_NEW_CONTENT = re.compile(r"새로운\s*(?:사례|예시|내용|사실|경험|근거|수치)")


class RefinerUnavailable(Exception):
    """LLM에 연결하지 못했거나 답을 읽을 수 없다."""


@dataclass(frozen=True)
class RefineInput:
    instruction: str  # 모호한 표현을 고친 지시문
    leftover: str  # 사전이 처리하지 못한 말
    directives: tuple[str, ...]  # 1차에서 만든 지침


class Refiner(Protocol):
    def refine(self, refine_input: RefineInput) -> tuple[str, ...]:
        """실패하면 RefinerUnavailable을 낸다."""
        ...


class OllamaRefiner:
    """이 컴퓨터에서 실행 중인 Ollama를 사용한다."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        url: str = "http://127.0.0.1:11434",
        timeout: float = 120,
    ) -> None:
        self._model = model
        self._url = url
        self._timeout = timeout

    def refine(self, refine_input: RefineInput) -> tuple[str, ...]:
        body = {
            "model": self._model,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 120},
            "format": {
                "type": "object",
                "properties": {
                    "directives": {"type": "array", "items": {"type": "string"}, "maxItems": _MAX_ADDED}
                },
                "required": ["directives"],
            },
            "messages": [
                {"role": "system", "content": catalog.refine_guide()},
                {"role": "user", "content": f"놓친 말: {refine_input.leftover}"},
            ],
        }
        request = urllib.request.Request(
            f"{self._url}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        # 회사나 학교의 프록시 설정이 있어도 이 컴퓨터로 바로 연결한다.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=self._timeout) as response:
                content = json.load(response)["message"]["content"]
            lines = json.loads(content)["directives"]
            if not all(isinstance(line, str) for line in lines):
                raise ValueError("지침이 문자열이 아닙니다")
            return tuple(lines)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RefinerUnavailable(str(error)) from error


def accept(lines: tuple[str, ...], refine_input: RefineInput) -> tuple[str, ...]:
    """믿을 수 없는 문장을 걸러 낸다."""
    numbers = set(re.findall(r"\d+", refine_input.instruction))
    instruction = refine_input.instruction
    source = re.sub(r"\s+", "", instruction)
    accepted: list[str] = []
    for line in lines:
        # 작은 모델은 문장 뒤에 따옴표나 쉼표를 붙이기도 한다.
        line = re.sub(r"(?<=다\.)[\s'\",]+$", "", line.strip().lstrip("-• "))
        # 몇 개로 나눌지는 지시에 없으면 정하지 않는다.
        line = _COUNT.sub(lambda m: m.group() if m.group() in instruction else f"짧은 {m[1]}으로", line)
        places = (re.sub(r"\s+", "", m.group()) for m in _PLACE.finditer(line))
        if (
            5 <= len(line) <= _MAX_LENGTH
            and len(re.findall(r"다\.", line)) == 1  # 한 문장
            and line.endswith("다.")
            and not _FOREIGN.search(line)
            and not _NEW_CONTENT.search(line)  # 원문에 없는 내용을 만들라는 지침
            and not re.search(r"['\"‘“]", line)  # 사용자의 말을 문서 속 표현으로 착각한 것
            and line not in (*refine_input.directives, *accepted)
            and set(re.findall(r"\d+", line)) <= numbers  # 지시에 없던 수치
            and all(place in source for place in places)
        ):
            accepted.append(line)
    return tuple(accepted[:_MAX_ADDED])
