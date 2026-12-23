"""강사가 오탐으로 확정한 튜터 질문을 1회용 예외로 다시 실행한다.

기존 run_tutor를 그대로 쓰고, Hook만 ApprovedRerunHooks로 바꾼다. 튜터 코드는 바꾸지 않는다.

순서:
1. 신고 건을 읽는다(RerunTicket). 서버 DB 값만 쓴다.
2. 신고·차단 이벤트·원래 튜터 턴이 같은 학습자·같은 규칙·같은 질문으로 이어지는지 확인한다.
3. 승인 여부, 이미 재실행했는지, 재시도 횟수, 재생성 가능한 규칙인지 확인한다(필수 규칙은 거부. 시험 중 질문의
   POST-EXAM-01만 시험이 끝난 뒤 예외 없이 학습 모드로 다시 실행한다).
4. 학습자 인증·수강·학습 범위·시험 상태를 지금 시점으로 다시 확인한다(verify). 원래 요청의 값을 믿지 않는다.
5. 점유(claim)에 성공해야 실행한다. 동시에 두 번 실행되지 않는다.
6. 실행한다. 예외는 이 학습자의 이 질문에만 쓸 수 있다(ApprovedRerunHooks가 확인한다).
7. 저장 전에 시험 상태를 다시 확인한다. 실행 중에 시험이 시작됐으면 결과를 버린다.
8. 결과를 저장한다(complete). 저장에 실패하거나 다른 작업이 먼저 저장했으면 결과를 내보내지 않는다.

점유를 푸는 경우: 모델 호출 실패, 저장 실패, 실행 후 재확인 실패, 예상하지 못한 오류. 다시 시도할 수 있지만
재시도 횟수(MAX_ATTEMPTS)를 넘으면 거부한다. 하네스가 다시 막은 경우는 그 결과를 저장하고 끝낸다.

운영 구현 제안(RerunPorts, 다음 백엔드 연동 단계):
- claim: 작업 트랜잭션 안에서 block_reports 행을 FOR UPDATE로 잠그고 exception_consumed_at·regenerated_turn_id가
  비어 있는지 본다. 워커가 죽으면 트랜잭션이 취소되어 점유가 사라지고, workflow_jobs 재시도로 이어진다.
- complete: 같은 트랜잭션에서 재생성 턴 저장, regenerated_turn_id·exception_consumed_at 기록, 감사 로그.
  regenerated_turn_id UNIQUE와 'IS NULL' 조건으로 중복 저장을 막는다.
- release: 트랜잭션 취소(rollback).
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from app.ai.tutor.models import TutorDeps, TutorModelError, TutorRequest, TutorResult
from app.ai.tutor.service import run_tutor
from app.ai.fp_judge.policy import ExamState, exam_ended, regeneration_scope
from app.safety.harness.context import Feature, HarnessContext, Mode
from app.safety.harness.hooks import ApprovedExemption, ApprovedRerunHooks, message_digest

APPROVED_STATUS = "false_positive"  # block_reports.status
MAX_ATTEMPTS = 3  # 유료 재실행 상한. 운영에서는 workflow_jobs.attempts로 센다(시험 보류는 세지 않는다)


class RerunStatus(StrEnum):
    REGENERATED = "regenerated"  # 출력 검사를 통과했고 저장했다
    STILL_BLOCKED = "still_blocked"  # 예외를 적용했지만 다른 검사가 막았다. 그 결과를 저장했다
    UNAVAILABLE = "unavailable"  # 모델 호출 실패 또는 저장 실패. 점유를 풀었다(재시도 가능)
    REFUSED = "refused"  # 실행하지 않았거나 결과를 버렸다


@dataclass(frozen=True)
class RerunTicket:
    """백엔드가 DB에서 읽은 신고 건, 차단 이벤트, 원래 튜터 턴. 학습자 입력이나 요청 본문에서 만들지 않는다.

    message는 tutor_turns.safe_message(이미 마스킹된 질문)다. 원문 질문은 저장돼 있지 않다.
    """

    report_id: str
    report_status: str
    rule_id: str
    learner_id: str
    course_id: str
    original_mode: Mode
    message: str
    event_rule_id: str
    event_user_id: str | None
    event_outcome: str
    turn_user_id: str
    turn_status: str
    regenerated_turn_id: str | None = None
    exception_consumed_at: datetime | None = None
    attempts: int = 0


@dataclass(frozen=True)
class VerifiedLearner:
    """서버가 지금 다시 확인한 실행 문맥. 확인에 실패하면 verify가 None을 돌려준다."""

    ctx: HarnessContext
    exam_state: ExamState | None = None  # 원래 질문이 시험 중이었을 때 그 시험의 현재 상태


class RerunPorts(Protocol):
    def load_ticket(self, report_id: str) -> RerunTicket | None: ...

    def verify(self, ticket: RerunTicket) -> VerifiedLearner | None: ...

    def claim(self, report_id: str) -> str | None:
        """원자적으로 점유하고 점유 표시(lease)를 돌려준다. 이미 점유·소비된 건이면 None."""

    def complete(self, lease: str, ticket: RerunTicket, result: TutorResult) -> bool:
        """결과를 한 번만 저장한다. 점유를 잃었거나 이미 저장됐으면 False. 저장 실패는 예외."""

    def release(self, lease: str) -> None:
        """점유를 푼다. 결과는 저장하지 않는다."""


HooksForRerun = Callable[[HarnessContext, ApprovedExemption], ApprovedRerunHooks]


@dataclass(frozen=True)
class RerunOutcome:
    status: RerunStatus
    report_id: str
    reason: str | None = None  # REFUSED·UNAVAILABLE 사유 코드
    result: TutorResult | None = None  # 저장까지 끝난 결과만 담는다
    exemption_applied: bool = False  # 실제로 예외 규칙 검사를 건너뛰었는지(감사 기록용)
    executed: bool = False  # 튜터 실행까지 갔는지(모델을 불렀을 수 있다)

    @property
    def held_for_exam(self) -> bool:
        """시험 중이라 실행하지 않고 미룬 건. 실패가 아니며, 시험이 끝나면 다시 등록된다."""
        return self.status is RerunStatus.REFUSED and self.reason == "exam_in_progress" and not self.executed

    @property
    def counts_as_attempt(self) -> bool:
        """재시도 횟수(MAX_ATTEMPTS)에 넣는가. 실행했거나 처리에 실패한 경우만 센다."""
        return self.executed or self.status is RerunStatus.UNAVAILABLE


def _transient_block(result: TutorResult) -> str | None:
    """규칙 위반(이벤트 있음)이 아닌 차단은 저장하지 않는다. 저장하면 1회용 예외를 장애로 써 버리므로 재시도한다.

    사용량 미확인, 검사기 판단 불가, 도구·호출 순서 오류가 해당한다. 승인 건과 질문이 다른 경우(exemption)만 예외로,
    다시 실행해도 같으므로 그대로 끝낸다.
    """
    if result.status == "blocked" and result.event is None and (result.block is None or result.block.source != "exemption"):
        return "guard_unavailable"
    return None


def _refuse(report_id: str, reason: str, *, executed: bool = False) -> RerunOutcome:
    return RerunOutcome(RerunStatus.REFUSED, report_id, reason, executed=executed)


def _link_problem(ticket: RerunTicket) -> str | None:
    """신고 → 차단 이벤트 → 원래 턴이 같은 학습자·규칙의 차단으로 이어지는지."""
    if ticket.event_outcome != "blocked" or ticket.turn_status != "blocked":
        return "not_a_block"
    if ticket.event_rule_id != ticket.rule_id:
        return "rule_mismatch"
    if ticket.turn_user_id != ticket.learner_id or ticket.event_user_id not in (None, ticket.learner_id):
        return "learner_mismatch"
    if not isinstance(ticket.message, str) or not ticket.message.strip():
        return "question_missing"
    return None


def _context_problem(ticket: RerunTicket, verified: VerifiedLearner | None) -> str | None:
    if verified is None:
        return "learner_not_verified"
    ctx = verified.ctx
    if ctx.user_id != ticket.learner_id or ctx.course_id != ticket.course_id or ctx.feature is not Feature.TUTOR:
        return "context_mismatch"
    if ctx.is_exam:  # 지금 진행 중인 시험이 있으면 어떤 답도 공개하지 않는다
        return "exam_in_progress"
    if ticket.original_mode is Mode.EXAM and not exam_ended(verified.exam_state):
        return "exam_in_progress"
    return None


def rerun_approved(
    report_id: str,
    *,
    ports: RerunPorts,
    deps_for: Callable[[HarnessContext], TutorDeps],
    hooks_for: HooksForRerun,
    run: Callable[[TutorRequest, TutorDeps], TutorResult] = run_tutor,
    unavailable: Callable[[TutorResult], str | None] = lambda result: None,
) -> RerunOutcome:
    """승인된 신고 한 건을 다시 실행한다. 승인되지 않았거나 확인에 실패하면 모델을 부르지 않는다.

    unavailable: 실행 뒤 '지금은 판단할 수 없음'(검사기 판단 불가 등) 사유를 돌려주면 저장하지 않고 재시도로 넘긴다.
    """
    ticket = ports.load_ticket(report_id)
    if ticket is None or ticket.report_id != report_id:
        return _refuse(report_id, "report_not_found")
    if ticket.report_status != APPROVED_STATUS:
        return _refuse(report_id, "not_approved")
    if ticket.regenerated_turn_id is not None or ticket.exception_consumed_at is not None:
        return _refuse(report_id, "already_rerun")
    if ticket.attempts >= MAX_ATTEMPTS:
        return _refuse(report_id, "retry_limit")
    problem = _link_problem(ticket)
    if problem:
        return _refuse(report_id, problem)
    try:
        allowed, scope_reason = regeneration_scope(ticket.rule_id, ticket.original_mode)
    except ValueError:  # 알 수 없는 규칙 ID(RuleConfigError 포함)
        return _refuse(report_id, "unknown_rule")
    if not allowed:
        return _refuse(report_id, scope_reason or "rule_not_exemptable")
    exemption = ApprovedExemption(report_id, ticket.rule_id, ticket.learner_id, message_digest(ticket.message))

    verified = ports.verify(ticket)
    problem = _context_problem(ticket, verified)
    if problem:
        return _refuse(report_id, problem)
    ctx = verified.ctx

    lease = ports.claim(report_id)
    if lease is None:
        return _refuse(report_id, "already_claimed")

    built: list[ApprovedRerunHooks] = []

    def factory(context: HarnessContext) -> ApprovedRerunHooks:
        hooks = hooks_for(context, exemption)
        if not isinstance(hooks, ApprovedRerunHooks) or hooks.exemption != exemption:
            raise TypeError("rerun requires ApprovedRerunHooks bound to this exemption")
        built.append(hooks)
        return hooks

    try:
        deps = replace(deps_for(ctx), hooks_factory=factory)
        result = run(TutorRequest(ticket.message, ctx), deps)
    except TutorModelError:
        ports.release(lease)
        return RerunOutcome(RerunStatus.UNAVAILABLE, report_id, "model_error", executed=True)
    except BaseException:
        ports.release(lease)
        raise

    transient = unavailable(result) or _transient_block(result)
    if transient:
        ports.release(lease)
        return RerunOutcome(RerunStatus.UNAVAILABLE, report_id, transient, executed=True)

    # 실행하는 동안 시험이 시작되거나 수강 상태가 바뀌었을 수 있다. 저장 직전에 다시 확인한다
    problem = _context_problem(ticket, ports.verify(ticket))
    if problem:
        ports.release(lease)
        return _refuse(report_id, problem, executed=True)

    try:
        saved = ports.complete(lease, ticket, result)
    except Exception:
        ports.release(lease)
        return RerunOutcome(RerunStatus.UNAVAILABLE, report_id, "save_failed", executed=True)
    if not saved:
        return _refuse(report_id, "already_saved", executed=True)

    applied = any(
        r.rule_id == exemption.rule_id and r.reason == "1회용 예외 적용" for h in built for r in h.results
    )
    status = RerunStatus.STILL_BLOCKED if result.status == "blocked" else RerunStatus.REGENERATED
    return RerunOutcome(status, report_id, result=result, exemption_applied=applied, executed=True)
