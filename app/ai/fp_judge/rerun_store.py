"""승인 후 재실행(rerun.py)의 PostgreSQL 구현. 기존 테이블과 컬럼만 쓴다(스키마 변경 없음).

한 작업(workflow_jobs 한 행)의 트랜잭션 안에서 쓴다. 워커(review_worker)처럼 호출자가 트랜잭션을 열고, 끝나면
커밋하거나 되돌린다.

- claim: block_reports 행을 FOR UPDATE SKIP LOCKED로 잠근다. 다른 트랜잭션이 잡고 있거나 이미 소비된 건이면 None.
  잠금은 트랜잭션이 끝날 때 풀린다. 워커가 죽으면 연결이 끊겨 트랜잭션이 취소되고, 저장된 것은 없다.
- verify: 학습자 계정(활성, learner), 수강, 진행 중 시험, 원래 시험의 종료 여부를 지금 값으로 다시 읽는다.
  학습자 행을 FOR NO KEY UPDATE로 잠가 재실행 중에 시험을 새로 시작하지 못하게 한다(튜터 질문과 같은 잠금).
- complete: 저장점(SAVEPOINT) 안에서 재생성 턴, (다시 막혔으면) 차단 이벤트, block_reports의
  regenerated_turn_id·exception_consumed_at·released_at, 감사 로그를 쓴다. 'IS NULL' 조건과 regenerated_turn_id
  UNIQUE가 중복 저장을 막는다. 저장 중 오류면 저장점까지 되돌려 아무것도 남기지 않고 예외를 올린다.
- release: 점유 표시를 버린다(잠금은 트랜잭션 종료 때 풀린다).

한계: 외부 LLM 호출은 정확히 한 번을 보장하지 않는다. 모델이 응답한 뒤 저장 전에 워커가 죽으면 다음 시도에서
모델을 다시 부른다(결과 저장은 한 번). 재생성 턴의 인용은 실행하는 쪽이 공개 인용 검사를 마치고
citations에 넣은 값만 저장한다. 넣지 않으면 빈 배열이다.
"""

from dataclasses import dataclass, field
from datetime import datetime
from secrets import token_hex

from psycopg import Connection
from psycopg.types.json import Jsonb

from app.ai.fp_judge.policy import exam_state
from app.ai.fp_judge.rerun import APPROVED_STATUS, RerunTicket, VerifiedLearner
from app.ai.tutor.models import TutorResult
from app.backend.learning.router import read_unit_summaries
from app.safety.harness.context import (
    ActiveExam,
    ExamNotActiveError,
    Feature,
    Mode,
    build_context,
)
from app.safety.harness.store import save_event

_TICKET_SQL = """
    SELECT r.report_id, r.status, r.regenerated_turn_id, r.exception_consumed_at,
        e.rule_id, e.user_id AS event_user_id, e.outcome AS event_outcome,
        o.mode, o.safe_message, o.status AS turn_status, o.unit_id, o.exam_session_id,
        t.user_id AS turn_user_id, t.course_id, t.thread_id
    FROM block_reports r
    JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor'
    JOIN tutor_turns o ON o.turn_id = e.turn_id
    JOIN tutor_threads t ON t.thread_id = o.thread_id
    WHERE r.report_id = %s
"""


@dataclass
class PostgresRerunPorts:
    db: Connection
    request_id: str
    attempts: int = 0  # workflow_jobs.attempts(실제 실행·실패 횟수. 시험 보류는 들어가지 않는다)
    # 이 작업의 실행·사용량·재생성 턴이 함께 쓰는 trace_id. verify를 다시 불러도 바뀌지 않는다
    trace_id: str = field(default_factory=lambda: token_hex(16))
    citations: list[dict] = field(default_factory=list)  # 공개 인용 검사를 통과한 인용. complete가 재생성 턴에 저장한다
    _origin: dict[str, dict] = field(default_factory=dict, repr=False)
    _leases: dict[str, str] = field(default_factory=dict, repr=False)

    def _now(self) -> datetime:
        return self.db.execute("SELECT clock_timestamp() AS now").fetchone()["now"]

    def load_ticket(self, report_id: str) -> RerunTicket | None:
        row = self.db.execute(_TICKET_SQL, (report_id,)).fetchone()
        if row is None:
            return None
        self._origin[report_id] = {
            "thread_id": row["thread_id"], "unit_id": row["unit_id"], "exam_session_id": row["exam_session_id"],
        }
        # 신고의 규칙은 차단 이벤트의 규칙이다(block_reports에 따로 저장된 규칙 칸이 없다)
        return RerunTicket(
            report_id=row["report_id"], report_status=row["status"], rule_id=row["rule_id"],
            learner_id=row["turn_user_id"], course_id=row["course_id"], original_mode=Mode(row["mode"]),
            message=row["safe_message"], event_rule_id=row["rule_id"], event_user_id=row["event_user_id"],
            event_outcome=row["event_outcome"], turn_user_id=row["turn_user_id"], turn_status=row["turn_status"],
            regenerated_turn_id=row["regenerated_turn_id"], exception_consumed_at=row["exception_consumed_at"],
            attempts=self.attempts,
        )

    def verify(self, ticket: RerunTicket) -> VerifiedLearner | None:
        origin = self._origin.get(ticket.report_id)
        account = self.db.execute(
            "SELECT active, role FROM users WHERE user_id = %s FOR NO KEY UPDATE", (ticket.learner_id,),
        ).fetchone()
        if origin is None or account is None or not account["active"] or account["role"] != "learner":
            return None
        member = self.db.execute(
            "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
            (ticket.learner_id, ticket.course_id),
        ).fetchone()
        if member is None:
            return None
        # 학습 범위는 튜터 질문과 같은 기준(백엔드의 단원 완료 집계)으로 다시 계산한다
        units = [u for u in read_unit_summaries(self.db, ticket.learner_id, ticket.course_id) if u["id"] is not None]
        # 잠그지 않고 읽는다. 진행 중이면 실행하지 않고, 없으면 잠글 행이 없다. 시험 제출은 시험 행을 쥔 채 이 작업 행을
        # 기다리므로(재등록), 여기서 시험 행을 기다리면 서로 다른 연결끼리 맞물려 끝나지 않는다
        active = self.db.execute(
            "SELECT exam_session_id FROM exam_sessions WHERE user_id = %s AND status = 'in_progress'",
            (ticket.learner_id,),
        ).fetchone()
        unit_id = origin["unit_id"] if origin["unit_id"] in {u["id"] for u in units} else None
        try:
            ctx = build_context(
                user_id=ticket.learner_id, course_id=ticket.course_id, feature=Feature.TUTOR, requested_mode="study",
                request_id=self.request_id, trace_id=self.trace_id, thread_id=origin["thread_id"],
                completed_unit_ids={u["id"] for u in units if u["completed"]},
                active_exam=ActiveExam(active["exam_session_id"], None) if active else None,
                current_unit_id=None if active else unit_id,
            )
        except (ExamNotActiveError, ValueError):
            return None
        original_exam = None
        if origin["exam_session_id"] is not None:
            exam = self.db.execute(
                "SELECT status FROM exam_sessions WHERE exam_session_id = %s AND user_id = %s",
                (origin["exam_session_id"], ticket.learner_id),
            ).fetchone()
            original_exam = exam_state(exam["status"] if exam else None)
        return VerifiedLearner(ctx, original_exam)

    def claim(self, report_id: str) -> str | None:
        row = self.db.execute(
            """
            SELECT report_id FROM block_reports
            WHERE report_id = %s AND status = %s AND regenerated_turn_id IS NULL AND exception_consumed_at IS NULL
            FOR UPDATE SKIP LOCKED
            """,
            (report_id, APPROVED_STATUS),
        ).fetchone()
        if row is None or report_id in self._leases.values():
            return None
        lease = f"lease-{token_hex(8)}"
        self._leases[lease] = report_id
        return lease

    def complete(self, lease: str, ticket: RerunTicket, result: TutorResult) -> bool:
        if self._leases.get(lease) != ticket.report_id:
            return False
        origin = self._origin[ticket.report_id]
        now = self._now()
        turn_id = f"turn-{token_hex(16)}"
        try:
            self._save(turn_id, now, origin, ticket, result)
        except _AlreadySaved:  # 다른 작업이 먼저 저장했다. 저장점까지 되돌렸다
            self._leases.pop(lease, None)
            return False
        del self._leases[lease]
        return True

    def _save(self, turn_id: str, now: datetime, origin: dict, ticket: RerunTicket, result: TutorResult) -> None:
        with self.db.transaction():  # 저장점. 오류면 여기까지 되돌리고 예외를 올린다
            self.db.execute(
                """
                INSERT INTO tutor_turns (
                    turn_id, thread_id, unit_id, exam_session_id, exam_question_id, mode,
                    safe_message, answer, status, request_id, trace_id, created_at, citations
                ) VALUES (%s, %s, %s, NULL, NULL, 'study', %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    turn_id, origin["thread_id"], origin["unit_id"], result.safe_message or ticket.message,
                    result.answer if result.status != "blocked" else None, result.status, self.request_id, self.trace_id,
                    now, Jsonb(self.citations),
                ),
            )
            if result.event is not None:
                save_event(self.db, result.event, turn_id=turn_id)
            updated = self.db.execute(
                """
                UPDATE block_reports
                SET regenerated_turn_id = %s, exception_consumed_at = %s,
                    released_at = CASE WHEN %s = 'answered' THEN %s END
                WHERE report_id = %s AND status = %s AND regenerated_turn_id IS NULL AND exception_consumed_at IS NULL
                RETURNING thread_id
                """,
                (turn_id, now, result.status, now, ticket.report_id, APPROVED_STATUS),
            ).fetchone()
            if updated is None:
                raise _AlreadySaved()
            self.db.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor_user_id, actor_name, actor_role, action, target_type, target_id,
                    after_data, request_id, approval_id, approval_type, thread_id, created_at
                ) VALUES (%s, NULL, 'fp_judge', 'system', 'harness.exception.applied', 'block_report', %s, %s, %s, %s,
                    'block_report', %s, %s)
                """,
                (
                    f"aud-{token_hex(16)}", ticket.report_id,
                    Jsonb({"ruleId": ticket.rule_id, "turnId": turn_id, "status": result.status}),
                    self.request_id, ticket.report_id, updated["thread_id"], now,
                ),
            )

    def release(self, lease: str) -> None:
        self._leases.pop(lease, None)


class _AlreadySaved(Exception):
    pass


def postgres_rerun_ports(db: Connection, *, request_id: str, attempts: int = 0) -> PostgresRerunPorts:
    return PostgresRerunPorts(db, request_id, attempts)
