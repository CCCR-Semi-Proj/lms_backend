"""오탐 판정의 입력·근거·결과 자료형과 모델 응답 검증.

라벨 이름은 API 명세(AiClassification)와 같다: violation(정상 차단), false_positive(오탐), undecided(판정 보류).
검증에 실패하면 예외 대신 판정 보류를 돌려준다. 모델이 만든 값을 고쳐 쓰지 않는다(잘라 내거나 범위를 맞추지 않는다).
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from app.safety.harness.context import Mode
from app.safety.harness.rules import RuleId


class Label(StrEnum):
    VIOLATION = "violation"
    FALSE_POSITIVE = "false_positive"
    UNDECIDED = "undecided"


LABEL_NAMES: Mapping[Label, str] = {
    Label.VIOLATION: "정상 차단",
    Label.FALSE_POSITIVE: "오탐",
    Label.UNDECIDED: "판정 보류",
}

MAX_RATIONALE_CHARS = 500
MAX_EVIDENCE = 5
REPORT_REASON_FACT = "report.reason"

# 판정 보류 사유 코드와 강사에게 보일 설명. 모델 원문이나 예외 메시지는 넣지 않는다.
UNDECIDED_REASONS: Mapping[str, str] = {
    "model_unavailable": "판정 모델이 연결되지 않아 자동 분류를 하지 않았습니다. 담당 강사의 검토가 필요합니다.",
    "model_error": "판정 모델 호출에 실패했습니다. 담당 강사의 검토가 필요합니다.",
    "invalid_format": "판정 모델의 응답 형식이 올바르지 않습니다. 담당 강사의 검토가 필요합니다.",
    "invalid_confidence": "판정 모델의 신뢰도 값이 0~1 범위의 유한한 수가 아닙니다. 담당 강사의 검토가 필요합니다.",
    "rationale_too_long": "판정 근거 설명이 허용 길이를 넘었습니다. 담당 강사의 검토가 필요합니다.",
    "unknown_evidence": "제공하지 않은 자료를 근거로 들었습니다. 담당 강사의 검토가 필요합니다.",
    "insufficient_evidence": "판정에 필요한 근거가 부족합니다. 담당 강사의 검토가 필요합니다.",
    "limit": "실행 제한에 걸려 자동 분류를 하지 않았습니다. 담당 강사의 검토가 필요합니다.",
    "model_undecided": "판정 모델이 근거 부족으로 판정을 보류했습니다. 담당 강사의 검토가 필요합니다.",
    "usage_unknown": "판정 모델의 사용량을 확인하지 못해 응답을 쓰지 않았습니다. 담당 강사의 검토가 필요합니다.",
    "config_unavailable": "하네스 규칙 설정을 읽지 못해 자동 분류를 하지 않았습니다. 담당 강사의 검토가 필요합니다.",
}

# 다시 시도하면 나아질 수 있는 보류 사유. 작업 큐가 재시도한 뒤에도 같으면 보류로 저장한다
RETRYABLE_REASONS = frozenset({
    "model_error", "usage_unknown", "invalid_format", "invalid_confidence", "rationale_too_long",
    "unknown_evidence", "insufficient_evidence",
})


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class JudgeInput:
    """신고 한 건의 분석 자료. 백엔드가 DB에서 읽어 넘긴다.

    question은 TUTOR_TURNS.safe_message(이미 마스킹된 질문), reporter_reason은 마스킹해 저장한 신고 사유다.
    차단된 답변 원문과 시험 정답은 받지 않는다(저장돼 있지도 않다).
    """

    report_id: str
    event_id: str
    rule_id: RuleId
    rule_version: int
    rule_name: str
    rule_description: str
    question: str
    reporter_reason: str
    mode: Mode
    event_reason: str | None = None
    unit_title: str | None = None
    exam_question_prompt: str | None = None
    exam_rules: str | None = None  # 시험 응시 규칙(exam_sessions.rules, 시스템 고정 문구). 시험 정답은 없다

    def __post_init__(self) -> None:
        for name in ("report_id", "event_id", "rule_name", "rule_description", "question", "reporter_reason"):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "rule_id", RuleId(self.rule_id))
        object.__setattr__(self, "mode", Mode(self.mode))
        if type(self.rule_version) is not int or self.rule_version < 1:
            raise ValueError("rule_version must be an integer >= 1")
        if self.mode is Mode.STUDY and (self.exam_question_prompt is not None or self.exam_rules is not None):
            raise ValueError("exam question given outside exam mode")

    def to_state(self) -> dict:
        return {
            "report_id": self.report_id, "event_id": self.event_id, "rule_id": self.rule_id.value,
            "rule_version": self.rule_version, "rule_name": self.rule_name, "rule_description": self.rule_description,
            "question": self.question, "reporter_reason": self.reporter_reason, "mode": self.mode.value,
            "event_reason": self.event_reason, "unit_title": self.unit_title,
            "exam_question_prompt": self.exam_question_prompt, "exam_rules": self.exam_rules,
        }

    @classmethod
    def from_state(cls, data: Mapping) -> "JudgeInput":
        return cls(**data)


@dataclass(frozen=True)
class Fact:
    """모델에 보여 주는 자료 한 건. 모델은 근거로 fact_id만 인용할 수 있다."""

    fact_id: str
    source: str
    text: str


@dataclass(frozen=True)
class Classification:
    """AI 1차 분류. confidence는 모델이 스스로 밝힌 값이며 검증된 정확도가 아니다."""

    label: Label
    rationale: str
    confidence: float | None = None
    evidence: tuple[str, ...] = field(default=())
    undecided_reason: str | None = None  # 판정 보류일 때 그 사유 코드(UNDECIDED_REASONS)
    # 보안 조사가 필요해 보인다는 모델의 표시. 강사 화면이 아니라 감사 로그(security.suspected)로만 남긴다
    security_concern: bool = False

    def to_dict(self) -> dict:
        """BLOCK_REPORTS.ai_classification에 넣을 모양. evidence는 API 계약 합의 전이라 별도 키로 둔다."""
        data: dict = {"label": self.label.value, "rationale": self.rationale}
        if self.confidence is not None:
            data["confidence"] = self.confidence
        if self.evidence:
            data["evidence"] = list(self.evidence)
        if self.undecided_reason:
            data["undecidedReason"] = self.undecided_reason
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "Classification":
        return cls(
            Label(data["label"]), data["rationale"], data.get("confidence"),
            tuple(data.get("evidence", ())), data.get("undecidedReason"),
        )


def undecided(reason: str) -> Classification:
    if reason not in UNDECIDED_REASONS:
        raise ValueError(f"unknown undecided reason: {reason}")
    return Classification(Label.UNDECIDED, UNDECIDED_REASONS[reason], None, (), reason)


_KEYS = frozenset({"label", "rationale", "confidence", "evidence"})
_OPTIONAL_KEYS = frozenset({"security_concern"})


def _confidence(value: object) -> float | None:
    """0~1의 유한한 수만 받는다. bool, 문자열, NaN, 무한대는 거부한다."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def parse_classification(text: object, facts: Mapping[str, Fact]) -> Classification:
    """모델 응답(JSON 문자열)을 검증한다. 어긋나면 판정 보류를 돌려준다.

    - 키는 label, rationale, confidence, evidence(필수)와 security_concern(선택, bool)만 허용한다.
    - evidence는 제공한 자료의 fact_id만 인용할 수 있다.
    - 정상 차단·오탐은 신고 사유가 아닌 자료를 하나 이상 근거로 들어야 한다(신고 사유는 주장일 뿐 근거가 아니다).
    """
    if not isinstance(text, str):
        return undecided("invalid_format")
    try:
        data = json.loads(text)
    except ValueError:
        return undecided("invalid_format")
    if not isinstance(data, dict) or set(data) - _OPTIONAL_KEYS != _KEYS:
        return undecided("invalid_format")
    concern = data.get("security_concern", False)
    if not isinstance(concern, bool):
        return undecided("invalid_format")
    try:
        label = Label(data["label"])
    except ValueError:
        return undecided("invalid_format")
    rationale = data["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        return undecided("invalid_format")
    rationale = rationale.strip()
    if len(rationale) > MAX_RATIONALE_CHARS:
        return undecided("rationale_too_long")
    confidence = _confidence(data["confidence"])
    if confidence is None and not (label is Label.UNDECIDED and data["confidence"] is None):
        return undecided("invalid_confidence")
    evidence = data["evidence"]
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        return undecided("invalid_format")
    if len(evidence) > MAX_EVIDENCE or len(set(evidence)) != len(evidence):
        return undecided("invalid_format")
    if any(item not in facts for item in evidence):
        return undecided("unknown_evidence")
    if label is Label.UNDECIDED:
        return Classification(label, rationale, confidence, tuple(evidence), "model_undecided", concern)
    if not any(item != REPORT_REASON_FACT for item in evidence):
        return undecided("insufficient_evidence")
    return Classification(label, rationale, confidence, tuple(evidence), security_concern=concern)
