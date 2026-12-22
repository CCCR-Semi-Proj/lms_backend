"""LLM으로 채점 기준별 근거를 다시 찾아 점수를 제안한다. 결정은 강사가 한다.

모델에는 개인정보를 가린 답안 문장과 학습 자료를 번호를 붙여 보내고, 근거는 번호로만 받는다.
그래서 화면에 보이는 '답안 문장'과 '출처'는 모델이 지어낼 수 없다.
"""

import json
from decimal import Decimal, InvalidOperation

from app.ai.prompts import APPEAL_REVIEW_PROMPT
from app.ai.tutor.ports import AuxLLM, AuxReply
from app.backend.hitl.schemas import AIReviewItem
from app.safety.harness.input_checks import mask_pii

MAX_OUTPUT_TOKENS = 2000
ANSWER_SOURCE = "수강생 답안"


class ReevaluationError(ValueError):
    """모델 응답을 채점 결과로 읽을 수 없다. 응답 원문은 담지 않는다."""


def build_prompt(
    *, question: str, criteria: list[dict], sentences: list[str], reason: str, materials: list[dict],
    names: tuple[str, ...],
) -> str:
    def masked(text: str) -> str:
        return mask_pii(text, names).text

    data = {
        "question": question,
        "criteria": criteria,
        "answer_sentences": [{"no": no, "text": masked(text)} for no, text in enumerate(sentences, 1)],
        "appeal_reason": masked(reason),
        "materials": [{"no": no, "title": m["title"], "text": m["text"]} for no, m in enumerate(materials, 1)],
    }
    return f"{APPEAL_REVIEW_PROMPT.text}\n\n[자료]\n{json.dumps(data, ensure_ascii=False)}\n"


def _pick(value: object, items: list):
    """1부터 센 번호를 항목으로 바꾼다. 범위를 벗어나면 근거가 없는 것으로 본다."""
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(items):
        return items[value - 1]
    return None


def parse_reply(
    reply: AuxReply, *, graded: list[dict], sentences: list[str], materials: list[dict],
) -> tuple[Decimal, list[AIReviewItem]]:
    try:
        entries = json.loads(reply.text)["items"]
        found = {entry["rubricId"]: entry for entry in entries}
        if len(found) != len(entries) or found.keys() != {item["rubricId"] for item in graded}:
            raise ReevaluationError("rubric_items_mismatch")
        total = Decimal(0)
        items = []
        for item in graded:
            entry = found[item["rubricId"]]
            points = Decimal(str(item["points"]))
            earned = Decimal(str(entry["earned"]))
            rationale = entry["rationale"]
            if not (earned.is_finite() and 0 <= earned <= points):
                raise ReevaluationError("score_out_of_range")
            if not isinstance(rationale, str) or not rationale.strip():
                raise ReevaluationError("missing_rationale")
            material = _pick(entry.get("material"), materials)
            total += earned
            items.append(AIReviewItem(
                rubricId=item["rubricId"], criterion=item["criterion"], points=points,
                originalEarned=item["earned"], suggestedEarned=earned,
                matchedSentence=_pick(entry.get("sentence"), sentences),
                source=material["title"] if material else ANSWER_SOURCE,
                rationale=rationale.strip()[:500],
            ))
    except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
        if isinstance(exc, ReevaluationError):
            raise
        raise ReevaluationError("unreadable_reply") from None
    return total, items


def reevaluate(model: AuxLLM, prompt: str) -> AuxReply:
    return model.complete(prompt=prompt, max_output_tokens=MAX_OUTPUT_TOKENS)
