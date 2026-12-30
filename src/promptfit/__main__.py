"""터미널에서 파이프라인을 직접 써 보는 도구. 실행: uv run python -m promptfit"""

import argparse
import sys
from pathlib import Path

from .contracts.pipeline import (
    Answer,
    Completed,
    EvidenceSource,
    NeedsAnswer,
    PromptRequest,
    TargetModel,
)
from .memory.in_memory import InMemoryStore
from .pipeline.refine import DEFAULT_MODEL, OllamaRefiner
from .pipeline.runner import PromptPipeline

END = "끝"

SOURCES = {
    EvidenceSource.REQUEST: "지시",
    EvidenceSource.DOCUMENT: "원본 문서",
    EvidenceSource.MEMORY: "메모리",
    EvidenceSource.DEFAULT: "기본값",
    EvidenceSource.USER_ANSWER: "답변",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m promptfit", description=__doc__)
    parser.add_argument("--target", type=TargetModel, choices=list(TargetModel), default="gpt")
    parser.add_argument("--document", type=Path, help="원본 문서(UTF-8 텍스트 파일). 이때는 지시문만 입력한다")
    parser.add_argument("--no-memory", action="store_true", help="메모리를 쓰지 않는다")
    parser.add_argument(
        "--llm",
        nargs="?",
        const=DEFAULT_MODEL,
        metavar="모델",
        help=f"사전이 놓친 의도를 로컬 LLM(Ollama)으로 보충한다. 기본 모델: {DEFAULT_MODEL}",
    )
    args = parser.parse_args()
    for stream in (sys.stdin, sys.stdout):
        if not stream.isatty():
            stream.reconfigure(encoding="utf-8")

    document = args.document.read_text(encoding="utf-8").strip() if args.document else None
    refiner = OllamaRefiner(args.llm) if args.llm else None
    pipeline = PromptPipeline(InMemoryStore(), refiner=refiner)
    print(f"원본 문서와 지시문을 함께 붙여넣고, 다음 줄에 {END}을 입력하세요.")
    print(f"바로 {END}을 입력하면 종료합니다. (정한 내용은 종료할 때까지 기억합니다)")
    try:
        while instruction := _read_prompt():
            result = pipeline.run(
                PromptRequest(
                    user_id="local",
                    conversation_id="terminal",
                    instruction=instruction,
                    document=document or None,
                    target_model=args.target,
                    use_memory=not args.no_memory,
                )
            )
            if isinstance(result, NeedsAnswer):
                result = pipeline.resume(result, _ask(result))
            _show(result)
    except (EOFError, KeyboardInterrupt):
        print()


def _read_prompt() -> str:
    """문서에는 빈 줄이 있으므로 END만 적은 줄이 나올 때까지 읽는다."""
    print("\n입력>")
    lines = []
    while (line := input()).strip() != END:
        lines.append(line)
    return "\n".join(lines).strip()


def _ask(pending: NeedsAnswer) -> Answer:
    question = pending.question
    print(f"\n{question.text}")
    for number, option in enumerate(question.options, 1):
        print(f"  {number}. {option}")
    while not (text := input("번호 또는 직접 입력> " if question.options else "직접 입력> ").strip()):
        pass
    if text.isdecimal() and 1 <= int(text) <= len(question.options):
        text = question.options[int(text) - 1]
    return Answer(slot=question.slot, value=text)


def _show(result: Completed) -> None:
    document = result.request.document
    print("\n--- 입력 분석 ---")
    print(f"원본 문서: {f'{len(document):,}자' if document else '없음'}")
    print(f"지시문: {result.request.instruction}")
    if result.revised_instruction:
        print(f"고친 지시문: {result.revised_instruction}")
    print(f"작업 유형: {result.task_type}")
    print("\n--- 반영한 조건 ---")
    for d in result.decisions:
        print(f"[{d.action.value}] {d.slot}: {d.value} ({SOURCES[d.evidence[0].source]})")
    for line in result.llm_directives:
        print(f"[LLM 추가] {line}")
    if result.unresolved_slots:
        print("빈칸: " + ", ".join(result.unresolved_slots))
    for issue in result.issues:
        print(f"주의: {issue.slot + ': ' if issue.slot else ''}{issue.message}")
    print(f"\n--- 최적화 프롬프트 ---\n{result.prompt}")


if __name__ == "__main__":
    main()
