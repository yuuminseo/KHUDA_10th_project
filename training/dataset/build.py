"""메모리가 없는 기본 판단 모델의 합성 학습 데이터를 만든다. 형식은 평가 계획서의 testset.jsonl과 같다.

    uv run python training/dataset/build.py --count 2000 --out data/train/intent_syn_v2.jsonl

정답(슬롯마다 action과 value)을 먼저 뽑고, 그 정답이 나오도록 요청 문장을 조합한다.
라벨 규칙은 training/dataset/README.md에 있다. 규칙을 바꾸면 README도 함께 고친다.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import documents as docs  # noqa: E402

CONFIRM, INFER, ASK = "CONFIRM", "INFER", "ASK"
WEIGHTS = {CONFIRM: 0.4, INFER: 0.3, ASK: 0.3}


# --- 말 조각 ---


@dataclass(frozen=True)
class Clause:
    """요청의 상황 설명. 따로 한 문장으로 쓰거나(casual, polite) 본문 앞에 이어 붙인다(joint)."""

    casual: str
    polite: str
    joint: str


def G(stem: str) -> Clause:
    """'~할 거'로 끝나는 말에서 세 형태를 만든다."""
    return Clause(f"{stem}야.", f"{stem}예요.", f"{stem}라")


def C(casual: str, polite: str, joint: str) -> Clause:
    return Clause(casual, polite, joint)


@dataclass
class Plan:
    """한 문항의 정답과 요청에 넣을 말."""

    slots: dict[str, dict] = field(default_factory=dict)
    advs: list[str] = field(default_factory=list)  # 동사 바로 앞에 놓는 말
    clauses: list[Clause] = field(default_factory=list)

    def set(self, slot: str, action: str, value: str) -> None:
        self.slots[slot] = {"value": value, "action": action}


def pick_action(rng: random.Random, allowed: dict[str, bool]) -> str:
    names = [a for a, ok in allowed.items() if ok]
    return rng.choices(names, weights=[WEIGHTS[a] for a in names])[0]


def add_vague(rng: random.Random, plan: Plan, vague: dict[str, list[str]], options: list[str]) -> str:
    """ASK인 슬롯에 뜻이 하나로 정해지지 않는 말을 가끔 넣고, 숨은 값은 그 말과 어울리게 고른다."""
    if vague and rng.random() < 0.35:
        phrase = rng.choice(list(vague))
        plan.advs.append(phrase)
        return rng.choice(vague[phrase])
    return rng.choice(options)


# --- 기본값이 있는 추가 슬롯 ---
# 요약·정리의 말투, 정리·교정·어조 변환의 분량-길이, 교정·어조 변환의 출력 형식-구조는
# 사용자가 말하지 않으면 기본값으로 INFER한다. 묻는 건 모호한 말을 했을 때뿐이다.

P_CONFIRM, P_ASK = 0.3, 0.15

TONE4 = ["유지", "합니다체", "해요체", "반말"]
LENGTH3 = ["원문과 비슷하게", "더 짧게", "더 길게"]
FORM3 = ["원문 형식 유지", "문단", "글머리표"]

TONE4_CONFIRM = {
    "유지": ["말투는 원문 그대로", "말투는 바꾸지 말고"],
    "합니다체": ["합니다체로", "'습니다'로 끝나게"],
    "해요체": ["해요체로", "'요'로 끝나게"],
    "반말": ["반말로", "편하게 반말로"],
}
TONE4_VAGUE = {"존댓말로": ["합니다체", "해요체"], "좀 더 공손하게": ["합니다체", "해요체"]}
LENGTH3_CONFIRM = {
    "원문과 비슷하게": ["길이는 지금이랑 비슷하게", "분량은 그대로 두고"],
    "더 짧게": ["더 짧게 줄여서", "분량은 확 줄여서"],
    "더 길게": ["좀 더 길게 늘려서", "설명을 덧붙여서 더 길게"],
}
FORM3_CONFIRM = {
    "원문 형식 유지": ["형식은 그대로 두고", "모양은 지금처럼 두고"],
    "문단": ["한 문단으로 이어서", "줄글로 이어서"],
    "글머리표": ["글머리표 형태로", "글머리표로 나눠서"],
}


def default_slot(rng, plan, slot, default, values, confirm, vague=None) -> None:
    """말하지 않으면 default로 INFER하는 슬롯. values는 이 문항에서 가능한 값이다."""
    vague = {p: [v for v in vs if v in values] for p, vs in (vague or {}).items()}
    vague = {p: vs for p, vs in vague.items() if vs}
    r = rng.random()
    if r < P_CONFIRM:
        value = rng.choice(values)
        plan.advs.append(rng.choice(confirm[value]))
        plan.set(slot, CONFIRM, value)
    elif vague and r < P_CONFIRM + P_ASK:
        phrase = rng.choice(list(vague))
        plan.advs.append(phrase)
        plan.set(slot, ASK, rng.choice(vague[phrase]))
    else:
        plan.set(slot, INFER, default)


# --- 요약 ---

SUM_OPTIONS = {
    "요약 범위": ["전체", "결정사항", "할 일"],
    "분량-길이": ["1줄", "3줄", "5줄", "한 문단"],
    "출력 형식-구조": ["문단", "글머리표", "표"],
    "말투": TONE4,
}
SUM_CONFIRM = {
    "요약 범위": {
        "전체": ["전체 내용을", "처음부터 끝까지 다", "빠짐없이 전체를"],
        "결정사항": ["결정된 것만", "정해진 사항만", "결정사항 위주로"],
        "할 일": ["해야 할 일만", "할 일 위주로", "누가 뭘 해야 하는지만"],
    },
    "분량-길이": {
        "1줄": ["한 줄로", "1줄로"],
        "3줄": ["세 줄로", "3줄로", "3줄 정도로"],
        "5줄": ["다섯 줄로", "5줄로", "5줄 정도로"],
        "한 문단": ["한 문단으로", "한 문단 정도로"],
    },
    "출력 형식-구조": {
        "문단": ["줄글로", "문단으로"],
        "글머리표": ["글머리표로", "불릿으로", "개조식으로"],
        "표": ["표로", "표로 만들어서"],
    },
}
# 보고서·메일·교수님 보고처럼 격식을 갖춰 낼 곳. 이 말이 있으면 말투는 '합니다체'(INFER)다.
SUM_FORMAL = {G("교수님께 회의 결론만 보고할 거"), G("보고서 본문에 그대로 넣을 거"), G("메일 본문에 붙일 거")}
SUM_INFER = {
    "요약 범위": {  # 회의록과 단톡 대화에만 쓴다. 강의 내용은 늘 '전체'다.
        "할 일": [G("내일부터 바로 각자 작업 시작할 거"), C("각자 챙길 일을 바로 나눠야 해.", "각자 챙길 일을 바로 나눠야 해요.", "각자 챙길 일을 바로 나눠야 해서")],
        "결정사항": [C("회의에 못 온 사람한테 뭐가 정해졌는지 알려 줘야 해.", "회의에 못 온 분께 뭐가 정해졌는지 알려 드려야 해요.", "회의에 못 온 사람한테 뭐가 정해졌는지 알려 줘야 해서"), G("교수님께 회의 결론만 보고할 거")],
    },
    "분량-길이": {
        "1줄": [C("무슨 얘기인지 한마디로만 알면 돼.", "무슨 얘기인지 한마디로만 알면 돼요.", "무슨 얘기인지 한마디로만 알면 돼서")],
    },
    "출력 형식-구조": {
        "표": [G("엑셀에 붙여 넣을 거")],
        "글머리표": [G("발표 슬라이드에 넣을 거")],
        "문단": [G("보고서 본문에 그대로 넣을 거"), G("메일 본문에 붙일 거")],
    },
}
SUM_VAGUE = {
    "요약 범위": {"핵심만": ["결정사항", "할 일"], "중요한 것만": ["결정사항", "할 일"]},
    "분량-길이": {"짧게": ["1줄", "3줄"], "간단히": ["1줄", "3줄"], "자세하게": ["5줄", "한 문단"]},
    "출력 형식-구조": {"보기 좋게": ["글머리표", "표"]},
}
SUM_OBJ = {
    "lecture": ["이 강의 내용", "이 필기", "이 부분", "이 설명"],
    "meeting": ["이 회의록", "회의 내용", "오늘 회의록"],
    "chat": ["이 단톡 내용", "단톡방 대화", "이 대화"],
}
SUM_VERB = (["요약해줘", "요약해 줘", "요약 좀 해줘", "요약 부탁해", "간추려 줘"], ["요약해 주세요", "요약 부탁드려요", "간추려 주세요"])


def gen_summary(rng: random.Random) -> tuple[dict, Plan, str, tuple]:
    doc = rng.choice(docs.SUMMARY)
    plan = Plan()
    slot = "요약 범위"
    if doc["kind"] == "lecture":
        if rng.random() < 0.25:
            plan.set(slot, CONFIRM, "전체")
            plan.advs.append(rng.choice(SUM_CONFIRM[slot]["전체"]))
        else:
            plan.set(slot, INFER, "전체")
    else:
        simple_slot(rng, plan, slot, SUM_OPTIONS, SUM_CONFIRM, SUM_INFER, SUM_VAGUE)
    simple_slot(rng, plan, "분량-길이", SUM_OPTIONS, SUM_CONFIRM, SUM_INFER, SUM_VAGUE)
    one_line = plan.slots["분량-길이"]["value"] == "1줄" and plan.slots["분량-길이"]["action"] != ASK
    if one_line:  # 한 줄이면 글머리표나 표가 될 수 없다.
        if rng.random() < 0.3:
            plan.set("출력 형식-구조", CONFIRM, "문단")
            plan.advs.append(rng.choice(SUM_CONFIRM["출력 형식-구조"]["문단"]))
        else:
            plan.set("출력 형식-구조", INFER, "문단")
    else:
        simple_slot(rng, plan, "출력 형식-구조", SUM_OPTIONS, SUM_CONFIRM, SUM_INFER, SUM_VAGUE)
    # 말투: 격식 있는 곳에 낸다는 말이 있으면 합니다체, 아무 말이 없으면 원문 말투 유지
    if SUM_FORMAL & set(plan.clauses):
        if rng.random() < P_CONFIRM:
            plan.set("말투", CONFIRM, "합니다체")
            plan.advs.append(rng.choice(TONE4_CONFIRM["합니다체"]))
        else:
            plan.set("말투", INFER, "합니다체")
    else:
        default_slot(rng, plan, "말투", "유지", TONE4, TONE4_CONFIRM, TONE4_VAGUE)
    obj = rng.choice(SUM_OBJ[doc["kind"]] + ["이거", "아래 내용"])
    return doc, plan, obj, SUM_VERB


def simple_slot(rng, plan, slot, options, confirm, infer, vague) -> None:
    """다른 슬롯과 얽히지 않는 슬롯 하나를 정한다."""
    cues = infer.get(slot, {})
    action = pick_action(rng, {CONFIRM: True, INFER: bool(cues), ASK: True})
    if action == CONFIRM:
        value = rng.choice(options[slot])
        plan.advs.append(rng.choice(confirm[slot][value]))
    elif action == INFER:
        value = rng.choice(list(cues))
        plan.clauses.append(rng.choice(cues[value]))
    else:
        value = add_vague(rng, plan, vague.get(slot, {}), options[slot])
    plan.set(slot, action, value)


# --- 정리 ---

ORG_OPTIONS = {
    "묶는 기준": ["주제별", "시간순", "담당자별", "중요도순"],
    "남길 내용": ["전부", "중복만 제거", "핵심만"],
    "출력 형식-구조": ["글머리표", "번호 목록", "소제목+글머리표", "표"],
    "분량-길이": LENGTH3,
    "말투": TONE4,
}
ORG_CONFIRM = {
    "묶는 기준": {
        "주제별": ["주제별로", "주제끼리 묶어서", "개념별로 묶어서"],
        "시간순": ["시간순으로", "날짜순으로", "시간 순서대로"],
        "담당자별": ["사람별로", "담당자별로", "누가 맡았는지 기준으로"],
        "중요도순": ["중요한 순서대로", "중요도순으로", "중요한 것부터 차례로"],
    },
    "남길 내용": {
        "전부": ["빠짐없이", "하나도 빼지 말고"],
        "중복만 제거": ["겹치는 건 빼고", "중복되는 것만 지우고", "같은 말 반복한 건 빼고"],
        "핵심만": ["핵심만", "중요한 것만 추려서", "핵심만 골라서"],
    },
    "출력 형식-구조": {
        "글머리표": ["글머리표로", "불릿으로"],
        "번호 목록": ["번호 매겨서", "번호 목록으로"],
        "소제목+글머리표": ["소제목 달아서", "소제목으로 나눠서"],
        "표": ["표로"],
    },
}
ORG_INFER = {
    "묶는 기준": {
        "담당자별": [C("팀원마다 자기 것만 따로 보내 줘야 해.", "팀원마다 자기 것만 따로 보내 줘야 해요.", "팀원마다 자기 것만 따로 보내 줘야 해서")],
        "시간순": [G("회고 발표에서 그동안 어떻게 진행됐는지 보여 줄 거")],
        "중요도순": [C("시간이 없어서 급한 것부터 봐야 해.", "시간이 없어서 급한 것부터 봐야 해요.", "시간이 없어서 급한 것부터 봐야 해서")],
    },
    "남길 내용": {
        "전부": [G("나중에 증빙 자료로 낼 거")],
        "핵심만": [G("시험 직전에 10분만 훑어볼 거")],
    },
    "출력 형식-구조": {
        "표": [G("엑셀로 옮길 거")],
    },
}
ORG_VAGUE = {
    "묶는 기준": {"깔끔하게": ORG_OPTIONS["묶는 기준"], "보기 좋게": ORG_OPTIONS["묶는 기준"]},
    "남길 내용": {"간단히": ["중복만 제거", "핵심만"]},
    "출력 형식-구조": {"한눈에 보이게": ["표", "소제목+글머리표"]},
}
ORG_VERB = (["정리해줘", "정리해 줘", "정리 좀 해줘", "정리 부탁해"], ["정리해 주세요", "정리 부탁드려요"])
ORG_OBJ = ["이 메모", "이 필기", "이거", "아래 내용", "메모한 거"]


# 남길 내용에 따라 분량-길이가 정해진다. 핵심만 남기면 짧아지고, 나머지는 원문과 비슷하다.
ORG_LENGTH_FOR_KEEP = {"전부": "원문과 비슷하게", "중복만 제거": "원문과 비슷하게", "핵심만": "더 짧게"}
ORG_LENGTH_ALLOWED = {"전부": ["원문과 비슷하게", "더 길게"], "중복만 제거": ["원문과 비슷하게", "더 짧게"], "핵심만": ["더 짧게"]}


def gen_organize(rng: random.Random):
    doc = rng.choice(docs.ORGANIZE)
    plan = Plan()
    for slot in ("묶는 기준", "남길 내용", "출력 형식-구조"):
        simple_slot(rng, plan, slot, ORG_OPTIONS, ORG_CONFIRM, ORG_INFER, ORG_VAGUE)

    # 분량-길이: 말하지 않으면 남길 내용에서 정해진다. 남길 내용을 물어야 하면 분량도 그 답에 따른다(ASK).
    keep = plan.slots["남길 내용"]
    slot = "분량-길이"
    if keep["action"] == ASK:
        if rng.random() < P_CONFIRM:
            value = rng.choice(ORG_LENGTH_ALLOWED[keep["value"]])
            plan.advs.append(rng.choice(LENGTH3_CONFIRM[value]))
            plan.set(slot, CONFIRM, value)
        else:
            plan.set(slot, ASK, ORG_LENGTH_FOR_KEEP[keep["value"]])
    else:
        default_slot(rng, plan, slot, ORG_LENGTH_FOR_KEEP[keep["value"]], ORG_LENGTH_ALLOWED[keep["value"]], LENGTH3_CONFIRM)

    default_slot(rng, plan, "말투", "유지", TONE4, TONE4_CONFIRM, TONE4_VAGUE)
    return doc, plan, rng.choice(ORG_OBJ), ORG_VERB


# --- 교정 ---

PRF_OPTIONS = {
    "수정 범위": ["맞춤법만", "문장 다듬기", "문단 구성까지"],
    "원문 유지 정도": ["최대", "보통", "자유"],
    "분량-길이": LENGTH3,
    "말투": ["유지", "합니다체", "해요체", "반말"],
    "출력 형식-구조": FORM3,
}


def keep_shape(rng: random.Random, plan: Plan) -> None:
    """교정·어조 변환의 분량-길이와 출력 형식-구조. 원문을 최대한 살리면 둘 다 원문 그대로다."""
    strict = plan.slots["원문 유지 정도"]["value"] == "최대"
    if plan.slots.get("수정 범위", {}).get("value") == "맞춤법만":
        strict = True
    default_slot(rng, plan, "분량-길이", "원문과 비슷하게", ["원문과 비슷하게"] if strict else LENGTH3, LENGTH3_CONFIRM)
    default_slot(rng, plan, "출력 형식-구조", "원문 형식 유지", ["원문 형식 유지"] if strict else FORM3, FORM3_CONFIRM)
KEEP_CONFIRM = {
    "최대": ["원문은 최대한 그대로 두고", "원래 표현은 최대한 살려서", "최소한으로만"],
    "보통": ["원래 느낌은 살리면서", "너무 많이 바꾸지는 말고"],
    "자유": ["문장은 완전히 바꿔도 괜찮으니까", "새로 쓴다는 느낌으로 자유롭게"],
}
KEEP_VAGUE = {"적당히": ["보통", "최대"]}
PRF_CONFIRM = {
    "수정 범위": {
        "맞춤법만": ["맞춤법만", "띄어쓰기랑 맞춤법만", "맞춤법이랑 오타만"],
        "문장 다듬기": ["어색한 문장 위주로", "문장을 매끄럽게", "문장 표현을 자연스럽게"],
        "문단 구성까지": ["문단 순서까지", "구성까지 같이", "문단 구성까지"],
    },
    "말투": {
        "유지": ["말투는 그대로 두고", "말투는 건드리지 말고"],
        "합니다체": ["합니다체로 통일해서"],
        "해요체": ["해요체로 맞춰서"],
        "반말": ["반말로 통일해서"],
    },
}
PRF_INFER = {
    "수정 범위": {
        "맞춤법만": [C("문장이랑 내용은 이미 검토받았어.", "문장이랑 내용은 이미 검토받았어요.", "문장이랑 내용은 이미 검토받아서")],
        "문장 다듬기": [C("읽어 보니 문장이 너무 어색해.", "읽어 보니 문장이 너무 어색해요.", "읽어 보니 문장이 너무 어색해서")],
        "문단 구성까지": [C("글 흐름이 뒤죽박죽이야.", "글 흐름이 뒤죽박죽이에요.", "글 흐름이 뒤죽박죽이라")],
    },
    "원문 유지 정도": {
        "최대": [C("내가 쓴 티가 나야 해.", "제가 쓴 티가 나야 해요.", "내가 쓴 티가 나야 해서")],
        "자유": [C("내용만 전달되면 표현은 상관없어.", "내용만 전달되면 표현은 상관없어요.", "내용만 전달되면 표현은 상관없어서")],
    },
}
PRF_VAGUE = {"수정 범위": {"깔끔하게": PRF_OPTIONS["수정 범위"], "좀 더 읽기 좋게": ["문장 다듬기", "문단 구성까지"]}}
FORMAL_CUES = [G("교수님께 제출할 거"), G("회사에 공식 문서로 낼 거")]
FORMAL_OK = {"prf-d01", "prf-d02", "prf-d05", "prf-d07", "prf-d08", "prf-d10", "prf-d11"}  # 공식적으로 낼 만한 글
FORMAL_TONES = {"다체", "합니다체"}
PRF_NAMES = {
    "prf-d01": "이 보고서", "prf-d02": "이 공지", "prf-d03": "이 후기", "prf-d04": "이 메시지",
    "prf-d05": "이 자소서", "prf-d06": "이 공지", "prf-d07": "이 독후감", "prf-d08": "이 메일",
    "prf-d09": "이 리뷰", "prf-d10": "이 글", "prf-d11": "이 소감문", "prf-d12": "이 메시지",
}
PRF_VERB = (["고쳐줘", "고쳐 줘", "교정해줘", "봐줘", "손봐 줘", "첨삭해 줘"], ["고쳐 주세요", "교정 부탁드려요", "봐 주세요"])


def gen_proofread(rng: random.Random):
    doc = rng.choice(docs.PROOFREAD)
    plan = Plan()

    # 수정 범위
    simple_slot(rng, plan, "수정 범위", PRF_OPTIONS, PRF_CONFIRM, PRF_INFER, PRF_VAGUE)
    scope = plan.slots["수정 범위"]["value"]
    spelling_only = scope == "맞춤법만" and plan.slots["수정 범위"]["action"] != ASK

    # 원문 유지 정도: 맞춤법만 고치면 '최대'로 정해진다.
    slot = "원문 유지 정도"
    if spelling_only:
        if rng.random() < 0.3:
            plan.set(slot, CONFIRM, "최대")
            plan.advs.append(rng.choice(KEEP_CONFIRM["최대"]))
        else:
            plan.set(slot, INFER, "최대")
    else:
        values = ["보통", "자유"] if scope == "문단 구성까지" else PRF_OPTIONS[slot]
        cues = {v: c for v, c in PRF_INFER[slot].items() if v in values}
        action = pick_action(rng, {CONFIRM: True, INFER: bool(cues), ASK: True})
        if action == CONFIRM:
            value = rng.choice(values)
            plan.advs.append(rng.choice(KEEP_CONFIRM[value]))
        elif action == INFER:
            value = rng.choice(list(cues))
            plan.clauses.append(rng.choice(cues[value]))
        else:
            vague = {p: [v for v in vs if v in values] for p, vs in KEEP_VAGUE.items()}
            value = add_vague(rng, plan, {p: vs for p, vs in vague.items() if vs}, values)
        plan.set(slot, action, value)

    # 말투: 맞춤법만 고치거나 한 가지 말투로 쓴 글이면 '유지'. 섞여 있으면 통일할 말투를 묻는다.
    slot = "말투"
    tone = doc["tone"]
    changeable = [t for t in ("합니다체", "해요체", "반말") if t != tone]
    if spelling_only:
        if rng.random() < 0.3:
            plan.set(slot, CONFIRM, "유지")
            plan.advs.append(rng.choice(PRF_CONFIRM[slot]["유지"]))
        else:
            plan.set(slot, INFER, "유지")
    else:
        formal = doc["id"] in FORMAL_OK
        action = pick_action(rng, {CONFIRM: True, INFER: True, ASK: tone == "mix"})
        if action == CONFIRM:
            value = rng.choice(doc["mix"] if tone == "mix" else ["유지", *changeable])
            plan.advs.append(rng.choice(PRF_CONFIRM[slot][value]))
        elif action == INFER:
            if formal and (tone == "mix" or rng.random() < 0.5):
                plan.clauses.append(rng.choice(FORMAL_CUES))
                value = "유지" if tone in FORMAL_TONES else "합니다체"
            elif tone == "mix":  # 단서를 넣을 수 없는 섞인 글은 묻는다.
                action, value = ASK, rng.choice(doc["mix"])
            else:
                value = "유지"
        else:
            value = rng.choice(doc["mix"])
        plan.set(slot, action, value)

    keep_shape(rng, plan)
    obj = rng.choice([PRF_NAMES[doc["id"]], PRF_NAMES[doc["id"]], "이 글", "이거", "아래 글"])
    return doc, plan, obj, PRF_VERB


# --- 어조 변환 ---

TON_OPTIONS = {
    "목표 말투": ["합니다체", "해요체", "반말"],
    "독자": ["상사", "동료", "고객", "친구", "교수"],
    "원문 유지 정도": ["최대", "보통", "자유"],
    "출력 형식-구조": FORM3,
    "분량-길이": LENGTH3,
}
READER_CONFIRM = {
    "상사": [G("팀장님께 보낼 거"), G("부장님께 보고할 거")],
    "동료": [G("팀원들한테 보낼 거"), G("같이 과제하는 동기들한테 보낼 거")],
    "고객": [G("고객분들께 안내할 거"), G("가게 손님들한테 보낼 거")],
    "친구": [G("친구한테 보낼 거"), G("친한 친구한테 보낼 거")],
    "교수": [G("교수님께 보낼 거"), G("지도 교수님께 드릴 거")],
}
READER_INFER = {
    "동료": [G("스터디 단톡방에 올릴 거"), G("과 동기 단톡방에 올릴 거")],
    "고객": [G("가게 리뷰 답글로 달 거")],
    "상사": [G("회사 주간 보고에 넣을 거")],
    "교수": [G("과제 질문 메일로 보낼 거")],
}
# 독자를 묻는 문항의 숨은 독자는 숨은 말투와 어울리게 고른다.
READERS_FOR_TONE = {"합니다체": ["상사", "고객", "교수", "동료"], "해요체": ["동료", "상사", "고객", "교수"], "반말": ["친구", "동료"]}
READER_TONE = {"상사": "합니다체", "고객": "합니다체", "교수": "합니다체", "친구": "반말"}  # 동료는 정해지지 않는다.
TARGET_CONFIRM = {
    "합니다체": ["합니다체로", "'습니다'로 끝나게"],
    "해요체": ["해요체로", "'요'로 끝나게"],
    "반말": ["반말로", "편하게 반말로"],
}
TARGET_INFER = {"합니다체": ["격식 있게", "공문처럼 딱딱하게"]}
TARGET_VAGUE = {"존댓말로": ["합니다체", "해요체"], "좀 더 공손하게": ["합니다체", "해요체"], "부드럽게": ["해요체", "반말"]}
TON_INFER_KEEP = {"자유": [C("분위기만 전달되면 돼.", "분위기만 전달되면 돼요.", "분위기만 전달되면 돼서")]}
TON_NAMES = {
    "ton-d01": "이 메시지", "ton-d02": "이 공지", "ton-d03": "이 안내문", "ton-d04": "이 메시지",
    "ton-d05": "이 메시지", "ton-d06": "이 메시지", "ton-d07": "이 안내문", "ton-d08": "이 편지",
    "ton-d09": "이 설명", "ton-d10": "이 설명", "ton-d11": "이 메시지", "ton-d12": "이 공지",
    "ton-d13": "이 메시지", "ton-d14": "이 메시지",
}
TON_VERB = (["바꿔줘", "바꿔 줘", "말투 바꿔줘", "고쳐 줘"], ["바꿔 주세요", "말투 바꿔 주세요"])


def gen_tone(rng: random.Random):
    for _ in range(100):
        result = _try_tone(rng)
        if result:
            return result
    raise RuntimeError("어조 변환 문항을 만들지 못했습니다")


def _try_tone(rng: random.Random):
    plan = Plan()
    # 독자: 원문에 받는 사람이 있으면 원문이 근거(CONFIRM)가 된다.
    reader_action = pick_action(rng, {CONFIRM: True, INFER: True, ASK: True})
    if reader_action == CONFIRM:
        doc = rng.choice(docs.TONE)
        reader = doc["addressee"] or rng.choice(TON_OPTIONS["독자"])
        if doc["addressee"] is None or rng.random() < 0.3:
            plan.clauses.append(rng.choice(READER_CONFIRM[reader]))
    else:
        doc = rng.choice([d for d in docs.TONE if d["addressee"] is None])
        if reader_action == INFER:
            reader = rng.choice(list(READER_INFER))
            plan.clauses.append(rng.choice(READER_INFER[reader]))
        else:
            reader = rng.choice(TON_OPTIONS["독자"])
    plan.set("독자", reader_action, reader)
    tone = doc["tone"]

    # 목표 말투: 독자가 정해지면 그 독자에게 맞는 말투로 정해진다(동료는 예외).
    slot = "목표 말투"
    implied = READER_TONE.get(reader) if reader_action != ASK else None
    if implied == tone:
        return None  # 같은 말투로 바꾸는 요청은 만들지 않는다.
    choices = [t for t in TON_OPTIONS[slot] if t != tone]
    if implied:
        if rng.random() < 0.3:
            plan.set(slot, CONFIRM, implied)
            plan.advs.append(rng.choice(TARGET_CONFIRM[implied]))
        else:
            plan.set(slot, INFER, implied)
    else:
        action = pick_action(rng, {CONFIRM: True, INFER: tone != "합니다체", ASK: True})
        if action == CONFIRM:
            value = rng.choice(choices)
            plan.advs.append(rng.choice(TARGET_CONFIRM[value]))
        elif action == INFER:
            value = "합니다체"
            plan.advs.append(rng.choice(TARGET_INFER[value]))
        else:
            vague = {p: [v for v in vs if v != tone] for p, vs in TARGET_VAGUE.items()}
            value = add_vague(rng, plan, {p: vs for p, vs in vague.items() if vs}, choices)
        plan.set(slot, action, value)

    if reader_action == ASK:
        target = plan.slots[slot]["value"]
        plan.set("독자", ASK, rng.choice(READERS_FOR_TONE[target]))

    simple_slot(rng, plan, "원문 유지 정도", TON_OPTIONS, {"원문 유지 정도": KEEP_CONFIRM},
                {"원문 유지 정도": TON_INFER_KEEP}, {"원문 유지 정도": KEEP_VAGUE})
    keep_shape(rng, plan)
    obj =rng.choice([TON_NAMES[doc["id"]], TON_NAMES[doc["id"]], "이 글", "이거", "아래 문장"])
    return doc, plan, obj, TON_VERB


# --- 글 작성 ---

WRT_OPTIONS = {
    "분량-길이": ["5문장 이내", "한두 문단", "세 문단 이상"],
    "말투": ["합니다체", "해요체", "반말"],
    "출력 형식-구조": ["문단", "글머리표", "문단+글머리표"],
}
WRT_CONFIRM = {
    "분량-길이": {
        "5문장 이내": ["다섯 문장 안으로", "5문장 이내로"],
        "한두 문단": ["한 문단으로", "한두 문단으로", "두 문단 정도로"],
        "세 문단 이상": ["세 문단 이상으로", "세 문단 넘게"],
    },
    "말투": TARGET_CONFIRM,
    "출력 형식-구조": {
        "문단": ["줄글로", "문단으로"],
        "글머리표": ["글머리표로", "개조식으로"],
        "문단+글머리표": ["문단에 글머리표를 섞어서", "설명은 문단으로, 중요한 건 글머리표로"],
    },
}
# 고를 수 있는 값이 하나뿐인 말은 INFER다("짧게"는 '5문장 이내'밖에 없다).
WRT_LENGTH_INFER = {"5문장 이내": ["짧게", "간단하게"], "세 문단 이상": ["길게", "자세하고 길게"]}
WRT_LENGTH_VAGUE = {"적당한 길이로": ["한두 문단", "5문장 이내"]}
# 독자를 알려 주는 말. 어울리는 글 종류에만 쓴다.
WRT_AUDIENCE = {
    "합니다체": [
        (G("교수님께 제출할 거"), {"서술형 답안", "메일", "발표 대본", "설명 글"}),
        (G("손님들 보라고 가게에 붙일 거"), {"안내 글", "공지"}),
        (G("회사 사람들한테 돌릴 거"), {"안내 글", "공지", "메일"}),
    ],
    "반말": [(G("친구들 단톡방에 올릴 거"), {"후기", "모집 글", "모집 공지", "홍보 글", "설명 글", "공지"})],
}
WRT_TONE_VAGUE = {"존댓말로": ["합니다체", "해요체"]}
PARAGRAPH_GENRES = {"발표 대본", "메일", "서술형 답안", "편지"}  # 줄글로 쓰는 글
WRT_GENRES = {
    "wrt-d01": ["모집 공지", "홍보 글"], "wrt-d02": ["발표 대본", "설명 글"], "wrt-d03": ["메일"],
    "wrt-d04": ["후기", "리뷰"], "wrt-d05": ["모집 글", "안내 글"], "wrt-d06": ["후기", "서술형 답안"],
    "wrt-d07": ["공지", "안내 글"], "wrt-d08": ["지원 동기 글"], "wrt-d09": ["안내 글", "설명 글"],
    "wrt-d10": ["후기", "블로그 글"], "wrt-d11": ["안내 글", "공지"], "wrt-d12": ["설명 글", "발표 대본"],
}
WRT_OBJ = ["이 메모로", "이 자료로", "이 내용으로", "아래 내용 가지고"]
WRT_VERB = (["써줘", "써 줘", "작성해 줘", "만들어 줘"], ["써 주세요", "작성해 주세요"])


def gen_write(rng: random.Random):
    plan = Plan()
    # 출력 형식을 먼저 정한다. 글 종류가 줄글이면 '문단'으로 정해진다.
    form_action = pick_action(rng, {CONFIRM: True, INFER: True, ASK: True})
    pairs = [(d, g) for d in docs.WRITE for g in WRT_GENRES[d["id"]]]
    if form_action == INFER:
        pairs = [(d, g) for d, g in pairs if g in PARAGRAPH_GENRES]
    elif form_action == ASK:
        pairs = [(d, g) for d, g in pairs if g not in PARAGRAPH_GENRES]
    doc, genre = rng.choice(pairs)
    if form_action == CONFIRM:
        value = rng.choice(WRT_OPTIONS["출력 형식-구조"])
        plan.advs.append(rng.choice(WRT_CONFIRM["출력 형식-구조"][value]))
    elif form_action == INFER:
        value = "문단"
    else:
        value = rng.choice(WRT_OPTIONS["출력 형식-구조"])

    # 분량
    slot = "분량-길이"
    action = pick_action(rng, {CONFIRM: True, INFER: True, ASK: True})
    if action == CONFIRM:
        length = rng.choice(WRT_OPTIONS[slot])
        plan.advs.append(rng.choice(WRT_CONFIRM[slot][length]))
    elif action == INFER:
        length = rng.choice(list(WRT_LENGTH_INFER))
        plan.advs.append(rng.choice(WRT_LENGTH_INFER[length]))
    else:
        length = add_vague(rng, plan, WRT_LENGTH_VAGUE, WRT_OPTIONS[slot])
    plan.set(slot, action, length)

    # 말투: 독자를 알려 주는 말이 있으면 INFER
    slot = "말투"
    cues = {t: [c for c, genres in items if genre in genres] for t, items in WRT_AUDIENCE.items()}
    cues = {t: cs for t, cs in cues.items() if cs}
    action = pick_action(rng, {CONFIRM: True, INFER: bool(cues), ASK: True})
    if action == CONFIRM:
        tone = rng.choice(WRT_OPTIONS[slot])
        plan.advs.append(rng.choice(WRT_CONFIRM[slot][tone]))
    elif action == INFER:
        tone = rng.choice(list(cues))
        plan.clauses.append(rng.choice(cues[tone]))
    else:
        tone = add_vague(rng, plan, WRT_TONE_VAGUE, WRT_OPTIONS[slot])
    plan.set(slot, action, tone)
    plan.set("출력 형식-구조", form_action, value)

    obj = f"{rng.choice(WRT_OBJ)} {genre}"
    return doc, plan, obj, WRT_VERB


# --- 요청 문장 조합 ---

FILLERS = ([" 고마워!", " ㅠㅠ", "!", " 급해!"], [" 감사합니다!", " 부탁드려요."])
ASIDES = (["오늘 안에 해 주면 좋겠어.", "급한 건 아니야."], ["오늘 안에 해 주시면 좋겠어요.", "급한 건 아니에요."])


def compose(rng: random.Random, plan: Plan, obj: str, verbs: tuple[list[str], list[str]], keep_obj: bool = False) -> str:
    polite = rng.random() < 0.25
    advs = plan.advs[:]
    clauses = plan.clauses[:]
    rng.shuffle(advs)
    rng.shuffle(clauses)

    joint = clauses.pop() if clauses and rng.random() < 0.5 else None
    sentences = [c.polite if polite else c.casual for c in clauses]

    words = []
    if joint:
        words.append(joint.joint)
    if obj and (keep_obj or advs == [] or rng.random() < 0.9):
        words.append(obj)
    tail = None
    if len(advs) >= 2 and advs[-1].endswith(("로", "게", "만", "히")) and rng.random() < 0.2:
        tail = advs.pop()  # 조건 하나는 뒤 문장으로 뺀다.
    words += advs
    words.append(rng.choice(verbs[1] if polite else verbs[0]))
    main = " ".join(words)
    if not main.endswith(("?", "!", ".")):
        main += "."
    if tail:
        main += f" {tail} {'해 주세요.' if polite else '해 줘.'}"

    if sentences and rng.random() < 0.5:
        parts = [main, *sentences]
    else:
        parts = [*sentences, main]
    if rng.random() < 0.1:
        parts.append(rng.choice(ASIDES[1] if polite else ASIDES[0]))
    text = " ".join(parts)
    if rng.random() < 0.15:
        text = text.rstrip(".") + rng.choice(FILLERS[1] if polite else FILLERS[0])
    return text


# --- 실행 ---

GENERATORS = {"요약": ("sum", gen_summary), "정리": ("org", gen_organize), "교정": ("prf", gen_proofread),
              "어조 변환": ("ton", gen_tone), "글 작성": ("wrt", gen_write)}
SLOT_ORDER = {"요약": list(SUM_OPTIONS), "정리": list(ORG_OPTIONS), "교정": list(PRF_OPTIONS),
              "어조 변환": list(TON_OPTIONS), "글 작성": list(WRT_OPTIONS)}
OPTIONS = {"요약": SUM_OPTIONS, "정리": ORG_OPTIONS, "교정": PRF_OPTIONS, "어조 변환": TON_OPTIONS, "글 작성": WRT_OPTIONS}


def make_record(rng: random.Random, task: str) -> dict:
    _, generate = GENERATORS[task]
    doc, plan, obj, verbs = generate(rng)
    slots = {name: plan.slots[name] for name in SLOT_ORDER[task]}
    for name, gold in slots.items():
        assert gold["value"] in OPTIONS[task][name], (task, name, gold)
    return {
        "id": "",
        "split": "",
        "memory_condition": "none",
        "request": compose(rng, plan, obj, verbs, keep_obj=task == "글 작성"),
        "document": doc["text"],
        "memory": [],
        "gold": {"task_type": task, "memory_ids": [], "slots": slots},
        "_doc": doc["id"],
    }


def grams(text: str) -> set[str]:
    text = text.replace(" ", "")
    return {text[i : i + 3] for i in range(len(text) - 2)}


def too_similar(request: str, banned: list[set[str]], limit: float = 0.5) -> bool:
    """평가 문항의 요청과 글자 3-gram 유사도(Jaccard)가 limit 이상이면 True."""
    g = grams(request)
    return any(len(g & b) / len(g | b) >= limit for b in banned)


def build(count: int, seed: int, val: float, test: float, exclude: list[str] = ()) -> list[dict]:
    rng = random.Random(seed)
    banned = [grams(q) for q in exclude]
    per_task = count // len(GENERATORS)
    records = []
    for task, (prefix, _) in GENERATORS.items():
        seen, made = set(), []
        while len(made) < per_task:
            record = make_record(rng, task)
            key = (record["request"], record["_doc"])
            if key in seen or too_similar(record["request"], banned):
                continue
            seen.add(key)
            made.append(record)
        rng.shuffle(made)
        n_val, n_test = round(per_task * val), round(per_task * test)
        for i, record in enumerate(made, 1):
            record["id"] = f"syn-{prefix}-{i:05d}"
            record["split"] = "val" if i <= n_val else "test" if i <= n_val + n_test else "train"
            del record["_doc"]
        records += made
    return records


def report(records: list[dict]) -> str:
    lines = [f"문항 {len(records)}개, 칸 {sum(len(r['gold']['slots']) for r in records)}개"]
    lines.append("split: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["split"] for r in records).items())))
    total = Counter(g["action"] for r in records for g in r["gold"]["slots"].values())
    lines.append("action: " + ", ".join(f"{a} {total[a]}" for a in (CONFIRM, INFER, ASK)))
    for task in GENERATORS:
        rows = [r for r in records if r["gold"]["task_type"] == task]
        for slot in SLOT_ORDER[task]:
            c = Counter(r["gold"]["slots"][slot]["action"] for r in rows)
            lines.append(f"  {task} / {slot}: " + ", ".join(f"{a} {c[a]}" for a in (CONFIRM, INFER, ASK)))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--out", default="data/train/intent_syn_v2.jsonl")
    parser.add_argument("--exclude", help="비슷하면 안 되는 요청 문장 파일(한 줄에 하나). 예: 50문항과 평가 문항의 요청")
    args = parser.parse_args()

    exclude = []
    if args.exclude:
        exclude = [line.strip() for line in Path(args.exclude).read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build(args.count, args.seed, args.val, args.test, exclude)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{out}에 저장했습니다.")
    print(report(records))


if __name__ == "__main__":
    main()
