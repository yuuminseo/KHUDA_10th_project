"""공개 한국어 지시문 데이터에서 5개 유형(요약·정리·교정·어조 변환·글 작성)의 요청을 모은다.

    uv run python training/dataset/collect.py fetch              # data/raw/hf 에 내려받기
    uv run python training/dataset/collect.py extract --exclude <50문항 요청 파일>

extract 결과(data/raw/candidates.jsonl)에는 라벨이 없다. 유형은 키워드로 추정한 값이다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build import grams, too_similar  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "hf"

# (이름, Hugging Face 저장소, 파일, 라이선스, 출처 종류)
FILES = [
    ("kullm-v2", "nlpai-lab/kullm-v2", "kullm-v2.jsonl", "apache-2.0", "번역·합성"),
    ("koalpaca", "heegyu/open-korean-instructions", "koalpaca.json", "mit", "번역·합성"),
    ("tagengo-ko", "werty1248/sharegpt-tagengo-gpt4-ko", "sharegpt_tagengo_ko.json", "apache-2.0", "실사용"),
    ("sharegpt-korean", "FreedomIntelligence/sharegpt-korean", "sharegpt-korean.json", "apache-2.0", "실사용"),
    ("ko-instruction", "CarrotAI/ko-instruction-dataset", "instruction_korean.json", "apache-2.0", "합성"),
]
WILDCHAT = ["allenai/WildChat-1M", "allenai/WildChat-4.8M"]
LICENSE = {name: lic for name, _, _, lic, _ in FILES} | {"wildchat-ko": "odc-by"}
ORIGIN = {name: kind for name, *_, kind in FILES} | {"wildchat-ko": "실사용"}


# ---------------------------------------------------------------- 내려받기


def fetch() -> None:
    for name, repo, path, _, _ in FILES:
        out = RAW / name / Path(path).name
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
        print("내려받기", url, flush=True)
        urllib.request.urlretrieve(url, out)
    out = RAW / "wildchat-ko" / "wildchat_ko.jsonl"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        fetch_wildchat(out)


def fetch_wildchat(out: Path) -> None:
    """datasets-server의 filter API로 한국어 대화만 받는다. 유해 판정(toxic) 대화는 뺀다."""
    seen, rows = set(), []
    for ds in WILDCHAT:
        offset = 0
        while True:
            query = urllib.parse.urlencode({
                "dataset": ds, "config": "default", "split": "train",
                "where": "\"language\"='Korean'", "offset": offset, "length": 100,
            })
            data = None
            for attempt in range(5):
                try:
                    with urllib.request.urlopen("https://datasets-server.huggingface.co/filter?" + query, timeout=60) as r:
                        data = json.loads(r.read())
                    break
                except Exception:  # noqa: BLE001 - 일시 오류는 다시 시도
                    time.sleep(3 * (attempt + 1))
            if data is None:
                print("실패", ds, offset)
                break
            batch = data.get("rows", [])
            for item in batch:
                row = item["row"]
                if row["conversation_hash"] in seen or row.get("toxic"):
                    continue
                seen.add(row["conversation_hash"])
                rows.append({
                    "dataset": ds, "conversation_hash": row["conversation_hash"],
                    "conversation": [{"role": t["role"], "content": t["content"]} for t in row["conversation"]],
                })
            offset += 100
            if not batch or offset >= data.get("num_rows_total", 0):
                break
        print(ds, len(rows), flush=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 읽기


def load_json(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # splitlines()는 문장 안의  도 줄바꿈으로 보므로 \n으로만 나눈다
        return [json.loads(line) for line in text.split("\n") if line.strip()]


def first_human(turns: list[dict]) -> str | None:
    for t in turns:
        if t.get("from", t.get("role")) in ("human", "user"):
            return t.get("value", t.get("content"))
    return None


def iter_source():
    """(출처, 원래 id, 지시, 입력)을 낸다. 대화는 첫 사용자 발화만 쓴다."""
    for r in load_json(RAW / "kullm-v2" / "kullm-v2.jsonl"):
        yield "kullm-v2", r["id"], r["instruction"], r.get("input") or ""
    for i, r in enumerate(load_json(RAW / "koalpaca" / "koalpaca.json")):
        # v1.1은 네이버 지식iN 질문이라 권리 관계가 불분명해 뺀다. v1.0은 Alpaca 번역이다.
        if r.get("source") != "koalpaca-v1.0":
            continue
        m = re.match(r"<usr>\s*(.*?)\n(?:<sys>\s*(.*?)\n)?<bot>", r["text"], re.S)
        if m:
            yield "koalpaca", str(i), m.group(1), m.group(2) or ""
    for name in ("tagengo-ko", "sharegpt-korean"):
        path = next((RAW / name).glob("*.json"))
        for r in load_json(path):
            text = first_human(r.get("conversations", []))
            if text:
                yield name, str(r.get("id")), text, ""
    for i, r in enumerate(load_json(RAW / "ko-instruction" / "instruction_korean.json")):
        yield "ko-instruction", str(i), r["instruction"], r.get("input") or ""
    path = RAW / "wildchat-ko" / "wildchat_ko.jsonl"
    if path.exists():
        for r in load_json(path):
            text = first_human(r["conversation"])
            if text:
                yield "wildchat-ko", r["conversation_hash"], text, ""


# ---------------------------------------------------------------- 유형 추정

# 먼저 맞는 유형을 쓴다. "요약 정리해줘"는 요약, "메일 말투 바꿔줘"는 어조 변환이다.
_CHANGE = r"(?:바꿔|바꾸|바뀌|변환|변경|다시\s*(?:써|작성)|편집|고쳐|고치|수정|다듬|써\s*줘|써줘|써\s*주|작성)"
TYPE_PATTERNS = [
    ("어조 변환", r"(?:말투|어조|톤|존댓말|반말|높임말|격식|공손|정중|친근|캐주얼|딱딱|부드럽|합니다체|해요체|다체)[^.?!\n]{0,15}" + _CHANGE),
    ("교정", r"(?:맞춤법|오탈자|오타|띄어쓰기|문법|철자|비문|어색한)[^.?!\n]{0,15}(?:수정|고쳐|고치|교정|검사|확인|봐|다듬|바로잡)"
           r"|교정\s*(?:해|하|을|좀|부탁)|첨삭|윤문|퇴고|(?:문장|글|문단|단락)[을를이가\s]*(?:좀\s*)?(?:다듬|매끄럽게|자연스럽게)"),
    ("요약", r"요약|간추려|줄여\s*(?:서|줘|주)|핵심만|summar"),
    ("정리", r"정리\s*(?:해|하|좀|부탁)|분류\s*해|묶어\s*(?:서|줘|주)|(?:목록|리스트|표)(?:으로|로)\s*(?:만들|정리|바꿔|변환|나타내)"),
    ("글 작성", r"(?:메일|이메일|편지|자기소개서|자소서|소개글|공지|안내문|대본|스크립트|보고서|후기|에세이|답안|축사|인사말|"
              r"메시지|문자|게시물|게시글|포스팅|칼럼|초대장|사과문|감사\s*인사|연설문|블로그\s*글|홍보\s*글|글)"
              r"[을를은는이가도\s]*(?:좀|하나|한\s*편|짧게|길게|간단히)?\s*(?:작성|써|써줘|써\s*줘|써주|만들어)"),
]
TYPE_RE = [(t, re.compile(p, re.I)) for t, p in TYPE_PATTERNS]

# 코드, 번역, 수학처럼 5개 유형이 아닌 요청
SKIP_RE = re.compile(r"```|def |function\s*\(|#include|SELECT |번역|translate|영어로|영문으로|코드|프로그램|파이썬|python|"
                     r"파워\s*쉘|powershell|bash|sql|쿼리|자바|javascript|html|css|api|함수|알고리즘|정규식|"
                     r"엑셀 함수|수식|방정식|계산해", re.I)
# 작업을 시키는 게 아니라 묻거나 분석하는 요청 (요약·글 작성에는 쓰지 않는다)
QUESTION_RE = re.compile(r"설명|분석|차이|방법|무엇|궁금|규칙|의미|평가|식별|찾으|찾아|추출|비교|어떤|어떻게|왜\b|인가요|일까요|나요\?")
HANGUL_RE = re.compile(r"[가-힣]")

REQ_MAX, DOC_MIN, DOC_MAX = 250, 40, 4000


def guess_type(text: str) -> str | None:
    for task, regex in TYPE_RE:
        if regex.search(text):
            return task
    return None


def hangul_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(HANGUL_RE.match(c)) for c in letters) / len(letters) if letters else 0.0


def split_request(text: str) -> tuple[str, str] | None:
    """한 덩어리의 발화를 (요청, 원문)으로 나눈다. 못 나누면 None."""
    text = text.strip()
    if len(text) <= REQ_MAX and "\n" not in text:
        return text, ""
    lines = [l for l in text.splitlines()]
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    if not nonempty:
        return None
    first, last = nonempty[0], nonempty[-1]
    for idx in (first, last):
        head = lines[idx].strip()
        if len(head) <= REQ_MAX and guess_type(head):
            rest = "\n".join(lines[:idx] + lines[idx + 1 :]).strip()
            return head, rest
    # "다음 글을 요약해줘: 본문" 꼴
    m = re.match(r"(.{4,%d}?[:：])\s*(.+)" % REQ_MAX, text, re.S)
    if m and guess_type(m.group(1)):
        return m.group(1).rstrip(":： "), m.group(2).strip()
    return None


def extract(exclude: list[str]) -> list[dict]:
    banned = [grams(q) for q in exclude]
    seen: set[str] = set()
    out = []
    for source, src_id, instruction, inp in iter_source():
        if not instruction or SKIP_RE.search(instruction):
            continue
        if inp:
            request, document = instruction.strip(), inp.strip()
        else:
            parts = split_request(instruction)
            if not parts:
                continue
            request, document = parts
        task = guess_type(request)
        if not task or len(request) > REQ_MAX or hangul_ratio(request) < 0.6:
            continue
        if task in ("어조 변환", "교정", "정리") and QUESTION_RE.search(request):
            continue
        if re.match(r"https?://\S+$", document):
            continue  # 원문 대신 링크만 있는 요청
        if task != "글 작성" and not (DOC_MIN <= len(document) <= DOC_MAX):
            continue  # 글 작성 말고는 고칠 원문이 있어야 한다
        if task == "글 작성" and len(document) > DOC_MAX:
            continue
        key = re.sub(r"\s+", "", request) + "|" + re.sub(r"\s+", "", document)[:200]
        if key in seen or too_similar(request, banned):
            continue
        seen.add(key)
        out.append({
            "id": f"pub-{len(out) + 1:05d}", "source": source, "source_id": src_id,
            "license": LICENSE[source], "origin": ORIGIN[source],
            "task_type_guess": task, "request": request, "document": document,
        })
    return out


def report(records: list[dict]) -> None:
    table = Counter((r["source"], r["task_type_guess"]) for r in records)
    tasks = ["요약", "정리", "교정", "어조 변환", "글 작성"]
    sources = sorted({r["source"] for r in records})
    print("출처".ljust(18) + "".join(t.rjust(8) for t in tasks) + "합계".rjust(8))
    for s in sources:
        row = [table[(s, t)] for t in tasks]
        print(s.ljust(18) + "".join(str(n).rjust(10) for n in row) + str(sum(row)).rjust(10))
    col = [sum(table[(s, t)] for s in sources) for t in tasks]
    print("합계".ljust(18) + "".join(str(n).rjust(10) for n in col) + str(sum(col)).rjust(10))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    ex = sub.add_parser("extract")
    ex.add_argument("--out", default=str(ROOT / "data" / "raw" / "candidates.jsonl"))
    ex.add_argument("--exclude", help="한 줄에 하나씩 적은, 비슷하면 안 되는 요청")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "fetch":
        fetch()
        return
    exclude = Path(args.exclude).read_text(encoding="utf-8").splitlines() if args.exclude else []
    records = extract([q for q in exclude if q.strip()])
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report(records)
    print(f"{len(records)}개 → {args.out}")


if __name__ == "__main__":
    main()
