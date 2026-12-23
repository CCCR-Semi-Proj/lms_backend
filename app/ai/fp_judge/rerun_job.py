"""승인 후 재실행 작업(workflow_jobs 'rerun_block_report')의 등록과 처리.

- 등록(enqueue_rerun): 강사가 오탐을 확정하고 재생성 계획이 eligible이면 오탐 판정 그래프의 record_decision이
  신고 상태 확정과 같은 트랜잭션에서 등록한다. 시험 중이라 미룬 건은 시험 종료 처리부가 종료 트랜잭션 안에서
  enqueue_reruns_after_exam(제출) 또는 enqueue_reruns_for_expired(시간 종료)를 부른다(submit_exam, expire_overdue_exams).
- 처리(run_rerun_job): 작업 워커(review_worker)가 부른다. rerun_store(PostgresRerunPorts)와
  ApprovedRerunHooks를 그대로 쓰고, 튜터 의존성은 조립 함수(TutorAssembly)로 받는다. 운영 조립은 rerun_tutor이며
  라우터와 같은 assemble_tutor를 쓴다.

워커와의 약속(review_worker의 기존 예외 처리와 같다):
- RerunUnavailable(ReviewUnavailable): 지금은 실행·저장할 수 없음. 워커가 retryable_failed로 두고 다시 시도한다.
- ReviewDataError("rerun_retry_limit"): 유료 재실행 상한(rerun.MAX_ATTEMPTS=3)에 닿음. 워커가 needs_check로 둔다.
  워커의 MAX_ATTEMPTS(6)보다 먼저 닿으므로 재실행 모델 호출은 실패 기록 기준 최대 3회다.
- 그 밖의 결과(재생성, 다시 차단돼 저장, 실행 거부)는 정상 종료다.
- 횟수: 워커는 outcome.counts_as_attempt가 False면 attempts를 올리지 않는다. 시험 보류(held_for_exam)는 실패가 아니라서
  세지 않고 정상 종료하며, 시험이 끝날 때만 다시 등록된다(보류 상태로 반복 실행되지 않는다).

사용량: 재실행은 시스템의 오탐을 복구하는 작업이라 시스템이 부담한다. 실행 권한의 주체(HarnessContext)는 실제 학습자
그대로 두고, llm_usage를 남기는 주체만 CallOwner.system(user_id NULL)으로 튜터 조립 함수에 넘긴다.

트랜잭션: 연결을 둘로 나눈다. 점유·재확인·결과 저장은 작업 트랜잭션 하나로 묶어 모두 남거나 모두 취소된다. 튜터의 조회와
llm_usage 기록은 자동 커밋 연결을 쓰므로, 응답을 받아 기록한 사용량은 뒤에서 오류가 나거나 작업 트랜잭션이 취소돼도 남는다.

한계: 외부 LLM 호출은 정확히 한 번을 보장하지 않는다. 워커 프로세스가 모델 응답 뒤 커밋 전에 죽으면 작업 트랜잭션이
취소되어 attempts가 늘지 않고, 그런 장애가 반복되면 모델 호출이 3회를 넘을 수 있다(결과 저장은 한 번, 사용량은 실제로
부른 만큼 남는다). 응답을 받은 뒤 기록하기 전에 죽거나 기록 자체가 실패한 호출의 사용량은 남지 않는다.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from secrets import token_hex

import psycopg
from psycopg import Connection, sql
from psycopg.errors import LockNotAvailable
from psycopg.rows import dict_row, tuple_row
from psycopg.types.json import Jsonb

from app.ai import hitl
from app.ai.fp_judge.policy import regeneration_scope
from app.ai.fp_judge.rerun import (
    APPROVED_STATUS,
    RerunOutcome,
    RerunStatus,
    rerun_approved,
)
from app.ai.fp_judge.rerun_store import postgres_rerun_ports
from app.ai.llm_calls import CallOwner, estimate_input_tokens
from app.ai.router import public_citations
from app.ai.tutor.aws_documentation import AWS_DOCUMENTATION_POLICY
from app.ai.tutor.models import BlockInfo, TutorDeps, TutorRequest, TutorResult, Usage
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.runtime import TutorRuntime, assemble_tutor
from app.ai.tutor.service import run_tutor
from app.backend.auth import accounts
from app.backend.hitl.rule_review import ReviewDataError
from app.backend.learning.router import read_unit_summaries
from app.safety.harness.context import HarnessContext, Mode
from app.safety.harness.hooks import (
    ApprovedRerunHooks,
    HarnessBlocked,
    InputPolicy,
    missing_checkers,
)
from app.safety.harness.metering import GuardMeter
from app.safety.harness.output_checks import SemanticChecker
from app.safety.harness.rules import RuleConfigError, RuleId
from app.safety.harness.store import load_rule_snapshot

RERUN_JOB_TYPE = "rerun_block_report"
LOCK_TIMEOUT = "5s"


class RerunUnavailable(hitl.ReviewUnavailable):
    """지금은 재실행·저장을 끝낼 수 없다. 워커가 잠시 뒤 다시 시도한다."""


@dataclass(frozen=True)
class RerunTutor:
    """재실행용 튜터 구성. 라우터(ask_tutor)와 같은 조립이어야 한다. 운영에서는 rerun_tutor가 만든다.

    deps.hooks_factory는 재실행이 ApprovedRerunHooks로 바꾼다. guard_failures는 검사 모델이 판단하지 못한
    기록(with_llm_guards가 채우는 목록)으로, 실행 뒤 비어 있지 않으면 저장하지 않고 재시도한다.
    usage_owner는 이 구성의 모델 호출이 llm_usage에 남는 주체다. 넘겨받은 시스템 주체를 그대로 쓰지 않으면 실행하지 않는다.
    meter가 있으면 재실행 Hook에 묶어 검사기 호출도 요청 토큰(LIM-TOKEN-01)에 넣는다. citation_runtime은 저장할 인용을
    다시 검사할 때 쓰는 검사기 구성이다. 없으면 인용을 검증할 수 없으므로 빈 배열로 저장한다.
    """

    deps: TutorDeps
    input_policy: InputPolicy | None
    semantic_checker: SemanticChecker | None
    usage_owner: CallOwner
    guard_failures: Sequence[str] = ()
    meter: GuardMeter | None = None
    citation_runtime: TutorRuntime | None = None


# (튜터용 자동 커밋 연결, 재실행 컨텍스트(실제 학습자, 학습 모드), 등록 사용자 이름, 사용량 기록 주체) -> RerunTutor
TutorAssembly = Callable[[Connection, HarnessContext, tuple[str, ...], CallOwner], RerunTutor]


def rerun_tutor(runtime: TutorRuntime) -> TutorAssembly:
    """라우터와 같은 assemble_tutor로 재실행용 튜터를 만드는 조립 함수. 워커가 run_rerun_job(job, tutor=...)에 넘긴다.

    모델 설정, 검사기, 재작성·재정렬, AWS 문서 검색은 assemble_tutor가 정한 그대로다. 모델이나 검사기가 준비되지 않았으면
    아무 모델도 부르지 않고 재시도로 넘긴다. 승인·수강·시험 상태 확인과 1회용 예외는 여기서 다루지 않는다.
    """

    def assemble(db: Connection, ctx: HarnessContext, names: tuple[str, ...], owner: CallOwner) -> RerunTutor:
        meter = GuardMeter(estimate_input_tokens)
        built = assemble_tutor(db, ctx, runtime, names, owner=owner, meter=meter)
        if built is None:
            raise RerunUnavailable("tutor_not_ready")
        checkers = built.hook_runtime
        return RerunTutor(
            built.deps, input_policy=checkers.input_policy, semantic_checker=checkers.semantic_checker,
            usage_owner=built.model.owner, guard_failures=built.guard_failures, meter=meter,
            citation_runtime=checkers,
        )

    return assemble


@contextmanager
def _tutor_database() -> Iterator[Connection]:
    """튜터의 조회와 llm_usage 기록에 쓰는 자동 커밋 연결. 작업 트랜잭션이 취소돼도 기록한 사용량은 남는다.

    작업 연결이 쥔 잠금(학습자, 신고)을 기다리는 쓰기를 하지 않는다. 시스템 사용량은 user_id가 NULL이라 users를 참조하지 않는다.
    모델 설정 행이 다른 세션에 잠겨 있으면 LOCK_TIMEOUT까지만 기다린다. 기록하지 못한 호출의 답변은 저장하지 않는다.
    """
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(accounts.AUTH_SCHEMA)))
        db.execute("SELECT set_config('lock_timeout', %s, false)", (LOCK_TIMEOUT,))
        yield db


def enqueue_rerun(
    db: Connection, *, report_id: str, thread_id: str, request_id: str, requeue_finished: bool = False,
) -> bool:
    """재실행 작업을 한 번만 등록한다. 등록하거나 다시 대기열에 넣었으면 True.

    같은 신고의 작업이 이미 있으면 그대로 둔다(그래프 재개가 다시 실행돼도 중복 없음).
    requeue_finished=True면 정상 종료(succeeded)된 작업을, 신고가 아직 소비되지 않았을 때만 다시 대기열에 넣는다
    (시험 중이라 미룬 건을 시험이 끝난 뒤 다시 실행). 실패 횟수(attempts)는 그대로 둔다.
    """
    row = db.execute(
        f"""
        INSERT INTO workflow_jobs AS j (
            job_type, subject_id, thread_id, status, payload, request_id, created_at, updated_at
        )
        VALUES (%s, %s, %s, 'queued', %s, %s, clock_timestamp(), clock_timestamp())
        ON CONFLICT (job_type, subject_id) DO {'''UPDATE SET status = 'queued', next_retry_at = NULL,
            last_error = NULL, updated_at = clock_timestamp()
        WHERE j.status = 'succeeded' AND EXISTS (
            SELECT 1 FROM block_reports r
            WHERE r.report_id = j.subject_id AND r.status = 'false_positive'
                AND r.regenerated_turn_id IS NULL AND r.exception_consumed_at IS NULL
        )''' if requeue_finished else 'NOTHING'}
        RETURNING j.subject_id
        """,
        (RERUN_JOB_TYPE, report_id, thread_id, Jsonb({"reportId": report_id}), request_id),
    ).fetchone()
    return row is not None


def _rerunnable_rule_ids() -> list[str]:
    """재생성 범위 판단(policy.regeneration_scope)을 그대로 따른다. 시험 질문의 POST-EXAM-01과 POST-SEC-02다."""
    return [rule.value for rule in RuleId if regeneration_scope(rule, Mode.EXAM)[0]]


def enqueue_reruns_after_exam(db: Connection, *, learner_id: str, request_id: str) -> int:
    """시험 종료 트랜잭션 안에서, exam_sessions를 submitted(또는 expired)로 바꾼 **뒤에** 부른다. 등록한 건수를 돌려준다.

    그 학습자의 오탐 확정·미소비·재생성 가능 규칙 신고를 모두 다시 등록한다. 시험 중이라 미룬 신고(원래 시험 턴)와,
    학습 중 신고였지만 실행 시점에 진행 중인 시험이 있어 거부된 건을 함께 처리한다.
    """
    # 호출하는 쪽 연결의 행 형식(dict_row 등)과 관계없이 읽는다
    rows = db.cursor(row_factory=tuple_row).execute(
        """
        SELECT r.report_id, r.thread_id
        FROM block_reports r
        JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor' AND e.outcome = 'blocked'
        JOIN tutor_turns o ON o.turn_id = e.turn_id
        JOIN tutor_threads t ON t.thread_id = o.thread_id
        WHERE t.user_id = %s AND r.status = %s AND e.rule_id = ANY(%s)
            AND r.regenerated_turn_id IS NULL AND r.exception_consumed_at IS NULL
        ORDER BY r.report_id
        """,
        (learner_id, APPROVED_STATUS, _rerunnable_rule_ids()),
    ).fetchall()
    return sum(
        enqueue_rerun(db, report_id=report_id, thread_id=thread_id, request_id=request_id, requeue_finished=True)
        for report_id, thread_id in rows
    )


def enqueue_reruns_for_expired(db: Connection, exam_session_ids: Sequence[str]) -> int:
    """시간이 끝나 서버가 닫은 시험(expire_overdue_exams의 반환값)의 학습자별로 다시 등록한다. 같은 트랜잭션에서 부른다."""
    if not exam_session_ids:
        return 0
    learners = db.cursor(row_factory=tuple_row).execute(
        "SELECT DISTINCT user_id FROM exam_sessions WHERE exam_session_id = ANY(%s) ORDER BY user_id",
        (list(exam_session_ids),),
    ).fetchall()
    request_id = f"req-{token_hex(16)}"  # 비전 작업자처럼 요청 없이 닫는 경우도 있다
    return sum(enqueue_reruns_after_exam(db, learner_id=user_id, request_id=request_id) for (user_id,) in learners)


def run_rerun_job(
    job: dict, *, tutor: TutorAssembly, run: Callable[[TutorRequest, TutorDeps], TutorResult] = run_tutor,
) -> RerunOutcome:
    """워커가 잠근 'rerun_block_report' 작업 한 건을 처리한다. 결과 저장은 이 함수의 트랜잭션 하나로 한다.

    사용량은 호출마다 따로 커밋한다. 예상하지 못한 오류는 그대로 올리며, 그때도 이미 기록한 사용량은 남는다.
    """
    if job.get("job_type") != RERUN_JOB_TYPE:
        raise ReviewDataError("invalid_job_type")
    try:
        outcome = _run(job, tutor, run)
    except LockNotAvailable:
        raise RerunUnavailable("lock_timeout") from None
    if outcome.status is RerunStatus.UNAVAILABLE:
        raise RerunUnavailable(outcome.reason or "unavailable")
    if outcome.status is RerunStatus.REFUSED and outcome.reason == "retry_limit":
        raise ReviewDataError("rerun_retry_limit")
    return outcome


def _run(
    job: dict, tutor: TutorAssembly, run: Callable[[TutorRequest, TutorDeps], TutorResult],
) -> RerunOutcome:
    with _tutor_database() as tutor_db, hitl.database() as db:
        # 워커가 작업 행을 쥔 채 이 함수를 기다린다. 작업 행을 기다리는 쪽(시험 종료의 재등록)이 쥔 잠금을 여기서 끝없이
        # 기다리면 서로 다른 연결이라 DB가 교착을 찾지 못하므로 시간을 정해 두고 포기한다
        db.execute("SELECT set_config('lock_timeout', %s, true)", (LOCK_TIMEOUT,))
        try:
            snapshot = load_rule_snapshot(db)
        except RuleConfigError:
            raise RerunUnavailable("config_unavailable") from None
        assembled: list[RerunTutor] = []
        bound: list[ApprovedRerunHooks] = []
        learner: dict = {}

        def names_for(user_id: str) -> tuple[str, ...]:
            row = db.execute("SELECT name FROM users WHERE user_id = %s", (user_id,)).fetchone()
            return (row["name"],) if row else ()

        def deps_for(ctx: HarnessContext) -> TutorDeps:
            learner["names"] = names_for(ctx.user_id)
            owner = CallOwner.system(ctx.request_id, ctx.trace_id)
            built = tutor(tutor_db, ctx, learner["names"], owner)
            if not isinstance(built, RerunTutor):
                raise TypeError("tutor assembly must return RerunTutor")
            if built.usage_owner != owner:  # 학습자 사용량으로 남을 구성이면 모델을 부르지 않는다
                raise RerunUnavailable("usage_owner_mismatch")
            # 라우터와 같이, 검사기가 빠졌으면 실행하지 않는다(실행하면 정책 위반이 아닌 차단이 저장된다)
            if missing_checkers(
                ctx, input_policy=built.input_policy, semantic_checker=built.semantic_checker,
                require_input_policy=snapshot.is_enabled(RuleId.PRE_SEC_01),
            ):
                raise RerunUnavailable("checker_missing")
            assembled.append(built)
            return built.deps

        def hooks_for(ctx: HarnessContext, exemption) -> ApprovedRerunHooks:
            built = assembled[-1]
            hooks = ApprovedRerunHooks(
                ctx, snapshot, tool_policies=(SEARCH_TOOL_POLICY, AWS_DOCUMENTATION_POLICY),
                semantic_checker=built.semantic_checker, input_policy=built.input_policy,
                registered_names=learner.get("names", ()), exemption=exemption,
            )
            bound.append(hooks)
            return built.meter.bind(hooks) if built.meter else hooks

        def run_and_check_citations(request: TutorRequest, deps: TutorDeps) -> TutorResult:
            """튜터 실행 뒤 일반 튜터와 같은 공개 인용 검사를 한다. 이 신고에서 승인된 규칙 하나만 건너뛴다.

            검사기 호출은 같은 요청 토큰에 넣는다. 검사기가 판단하지 못하면 guard_failures에 남아 저장하지 않고 재시도하며,
            요청 토큰 상한을 넘으면 답변 대신 그 차단을 결과로 돌려준다.
            """
            result, built = run(request, deps), assembled[-1]
            if built.citation_runtime is None or built.guard_failures or not result.citations:
                return result
            ctx, hooks = request.ctx, bound[-1]
            titles = {u["id"]: u["title"] for u in read_unit_summaries(db, ctx.user_id, ctx.course_id)}
            block = None
            try:
                with hooks.citation_check():
                    citations = public_citations(
                        result, ctx, snapshot, built.citation_runtime, titles, learner["names"], None,
                        exempted_rule_ids=hooks.exemption.exempted_rule_ids,
                    )
                ports.citations = [citation.model_dump() for citation in citations]
            except HarnessBlocked as exc:
                block = BlockInfo(source=exc.block.source, reason=exc.block.reason, rule_id=exc.block.rule_id)
            limits = hooks.limits
            result = replace(result, usage=Usage(
                limits.input_tokens, limits.output_tokens, limits.llm_calls, result.usage.model,
            ))
            if block is None:
                return result
            return replace(result, status="blocked", answer=None, citations=(), block=block, event=hooks.event)

        def unavailable(result: TutorResult) -> str | None:
            # 라우터와 같이, 요청 토큰 상한을 실제로 넘긴 것은 검사기가 함께 실패했어도 장애가 아니라 위반이다
            if result.event is not None and result.event.rule_id == RuleId.LIM_TOKEN_01:
                return None
            return "guard_unavailable" if assembled and assembled[-1].guard_failures else None

        ports = postgres_rerun_ports(db, request_id=job["request_id"], attempts=job["attempts"])
        return rerun_approved(
            job["subject_id"], ports=ports, deps_for=deps_for, hooks_for=hooks_for, run=run_and_check_citations,
            unavailable=unavailable,
        )
