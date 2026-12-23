"""강사 결정 이후의 처리 계획.

AI 분류는 이 계획에 쓰지 않는다. 강사 결정, 차단 규칙, 시험 상태만으로 정한다.
오탐 확정과 재생성 가능 여부는 따로 판단한다. 재생성 가능한 규칙은 하네스의 1회용 예외 범위(현재 POST-SEC-02)와 같다.
이 모듈은 계획만 만든다. 실제 재생성, 예외 소비, DB 저장은 하지 않는다.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from app.backend.assessment.exam_results import ENDED_STATUSES
from app.safety.harness.context import Mode
from app.safety.harness.output_checks import _exemptions  # 하네스와 같은 예외 범위를 쓰기 위해 재사용한다
from app.safety.harness.rules import MANDATORY_RULES, MandatoryRuleError, RuleConfigError, RuleId

MAX_DECISION_REASON_CHARS = 4000


class DecisionAction(StrEnum):
    FALSE_POSITIVE = "false_positive"
    UPHOLD = "uphold"


class ExamState(StrEnum):
    IN_PROGRESS = "in_progress"
    SUBMITTED = "submitted"
    EXPIRED = "expired"  # 제출 없이 시간이 끝나 서버가 닫음(app.backend.assessment.expiry)


def exam_state(status: str | None) -> ExamState:
    """exam_sessions.status를 시험 상태로. 모르는 값이거나 기록이 없으면 진행 중으로 본다(공개하지 않는다)."""
    return ExamState(status) if status in ENDED_STATUSES else ExamState.IN_PROGRESS


def exam_ended(state: ExamState | str | None) -> bool:
    """끝난 시험인가. 기준은 백엔드의 ENDED_STATUSES(제출, 시간 종료)와 같다."""
    return state is not None and ExamState(state).value in ENDED_STATUSES


class Regeneration(StrEnum):
    NOT_APPLICABLE = "not_applicable"  # 차단 유지
    NOT_ALLOWED = "not_allowed"        # 오탐 확정이지만 예외를 줄 수 없는 규칙
    WAIT_EXAM_END = "wait_exam_end"    # 시험이 끝난 뒤에 재생성·공개
    ELIGIBLE = "eligible"              # 1회용 예외로 재생성 가능


class InvalidDecisionError(ValueError):
    """강사 결정 값이 잘못됐다. 메시지에 입력 원문을 넣지 않는다."""


@dataclass(frozen=True)
class InstructorDecision:
    action: DecisionAction
    reason: str
    decided_by: str

    @classmethod
    def from_resume(cls, value: object) -> "InstructorDecision":
        if not isinstance(value, Mapping):
            raise InvalidDecisionError("decision must be a mapping")
        try:
            action = DecisionAction(value.get("action"))
        except ValueError:
            raise InvalidDecisionError("unknown decision action") from None
        reason, decided_by = value.get("reason"), value.get("decided_by")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_DECISION_REASON_CHARS:
            raise InvalidDecisionError("decision reason is required")
        if not isinstance(decided_by, str) or not decided_by.strip():
            raise InvalidDecisionError("decided_by is required")
        return cls(action, reason.strip(), decided_by)


def regeneration_scope(rule_id: RuleId | str, mode: Mode | str | None = None) -> tuple[bool, str | None]:
    """이 규칙의 오탐을 답변 재생성으로 복구할 수 있는지와, 안 되면 그 사유 코드. mode는 원래 질문의 모드다.

    시험 중 질문을 막은 POST-EXAM-01은 시험이 끝난 뒤 학습 모드로 다시 실행한다. 학습 모드에는 그 규칙이 적용되지
    않으므로 필수 규칙을 끄지 않는다(exempted_rule_ids는 비어 있다).
    """
    rule = RuleId(rule_id)
    if rule is RuleId.POST_EXAM_01 and mode is not None and Mode(mode) is Mode.EXAM:
        return True, None
    if rule in MANDATORY_RULES:
        return False, "mandatory_rule"
    try:
        _exemptions([rule.value])
    except MandatoryRuleError:
        return False, "mandatory_rule"
    except RuleConfigError:
        return False, "rule_not_exemptable"
    return True, None


@dataclass(frozen=True)
class ReleasePlan:
    """강사 결정 뒤 할 일.

    may_publish_now: 재생성한 답변이 나머지 하네스 검사를 모두 통과했을 때 바로 공개해도 되는 시점인지다.
    재생성이나 검사 통과를 뜻하지 않는다.
    """

    status: str  # BLOCK_REPORTS.status: false_positive | upheld
    regeneration: Regeneration
    exempted_rule_ids: tuple[str, ...] = ()
    reason: str | None = None
    may_publish_now: bool = False

    def to_dict(self) -> dict:
        return {
            "status": self.status, "regeneration": self.regeneration.value,
            "exempted_rule_ids": list(self.exempted_rule_ids), "reason": self.reason,
            "may_publish_now": self.may_publish_now,
        }


def plan_release(
    decision: InstructorDecision, rule_id: RuleId | str, mode: Mode | str, exam_state: ExamState | str | None,
) -> ReleasePlan:
    """서버가 시험 종료(제출 또는 시간 종료)를 확인하기 전까지 공개하지 않는다. 시험 상태를 모르면 진행 중으로 본다."""
    if decision.action is DecisionAction.UPHOLD:
        return ReleasePlan("upheld", Regeneration.NOT_APPLICABLE)
    allowed, why = regeneration_scope(rule_id, mode)
    if not allowed:
        return ReleasePlan("false_positive", Regeneration.NOT_ALLOWED, reason=why)
    exempt = () if RuleId(rule_id) is RuleId.POST_EXAM_01 else (RuleId(rule_id).value,)
    if Mode(mode) is Mode.EXAM and not exam_ended(exam_state):
        return ReleasePlan("false_positive", Regeneration.WAIT_EXAM_END, exempt, "exam_in_progress")
    return ReleasePlan("false_positive", Regeneration.ELIGIBLE, exempt, may_publish_now=True)
