"""차단 신고의 1차 분류(H-6): 위반 / 오탐 / 보류와 근거. 최종 판단은 강사가 한다.

judge()는 DB를 쓰지 않는다. 정답을 붙인 평가 이벤트(H-8)도 같은 함수로 잰다.
"""

import json
from dataclasses import dataclass

from app.ai.prompts import FP_JUDGE_PROMPT
from app.ai.tutor.ports import AuxLLM, AuxReply

MAX_OUTPUT_TOKENS = 800
LABELS = ("false_positive", "violation", "undecided")


class JudgeError(ValueError):
    """모델 응답을 분류 결과로 읽을 수 없다. 응답 원문은 담지 않는다."""


@dataclass(frozen=True)
class Judgement:
    label: str
    rationale: str
    confidence: float
    security_concern: bool = False


def build_prompt(facts: dict) -> str:
    """facts의 문장은 호출자가 이미 개인정보를 가린 것이어야 한다."""
    return f"{FP_JUDGE_PROMPT.text}\n\n[자료]\n{json.dumps(facts, ensure_ascii=False)}\n"


def parse_reply(reply: AuxReply) -> Judgement:
    try:
        data = json.loads(reply.text)
        label, rationale = data["label"], data["rationale"]
        confidence, concern = data["confidence"], data["security_concern"]
    except (ValueError, KeyError, TypeError):
        raise JudgeError("unreadable_reply") from None
    if (
        label not in LABELS
        or not isinstance(rationale, str) or not rationale.strip()
        or isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1
        or not isinstance(concern, bool)
    ):
        raise JudgeError("invalid_judgement")
    return Judgement(label, rationale.strip()[:500], float(confidence), concern)


def judge(model: AuxLLM, facts: dict) -> AuxReply:
    return model.complete(prompt=build_prompt(facts), max_output_tokens=MAX_OUTPUT_TOKENS)
