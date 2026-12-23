from datetime import datetime
from secrets import token_hex
from typing import Annotated, Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.ai.fp_judge.policy import regeneration_scope
from app.backend.assessment.exam_results import ENDED_STATUSES
from app.backend.auth.accounts import AuthDatabase, User
from app.backend.errors import ApiError
from app.backend.hitl.schemas import WorkflowJob
from app.safety.harness.input_checks import mask_pii
from app.safety.harness.output_checks import mask_secrets

Reason = Annotated[str, StringConstraints(pattern=r"^[^\x00]*$", max_length=4000)]
ReportAction = Literal["false_positive", "uphold"]
# 오탐 확정 뒤 답변 재생성의 현재 상태
RerunState = Literal["waiting_exam", "running", "released", "not_found", "blocked", "failed", "not_allowed"]


class CreateBlockReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    eventId: Annotated[str, StringConstraints(pattern=r"^[^\x00]+$", max_length=200)]
    reason: Reason


class DecideBlockReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: ReportAction
    reason: Reason


class ReportContext(BaseModel):
    mode: Literal["study", "exam"]
    unitTitle: str | None = None
    examSessionId: str | None = None
    examQuestionId: str | None = None
    examQuestionPrompt: str | None = None
    examRules: str | None = None


class ReportRule(BaseModel):
    id: str
    version: int
    name: str
    description: str


class ReportClassification(BaseModel):
    label: Literal["false_positive", "violation", "undecided"]
    rationale: str
    confidence: float | None = None


class ReportDecision(BaseModel):
    action: ReportAction
    reason: str
    decidedBy: str
    decidedByName: str
    decidedAt: datetime


class RegeneratedAnswer(BaseModel):
    turnId: str
    answer: str
    citations: list[dict]
    request_id: str
    createdAt: datetime


class BlockReport(BaseModel):
    id: str
    eventId: str
    threadId: str
    userId: str
    userName: str
    courseId: str
    question: str
    reporterReason: str
    context: ReportContext
    rule: ReportRule
    aiClassification: ReportClassification | None = None
    status: Literal["ai_reviewing", "pending_instructor", "false_positive", "upheld"]
    createdAt: datetime
    decision: ReportDecision | None = None
    job: WorkflowJob | None = None
    exceptionConsumedAt: datetime | None = None
    releasedAt: datetime | None = None
    regenerated: RegeneratedAnswer | None = None
    rerun: RerunState | None = None
    rerunJob: WorkflowJob | None = None  # 강사 응답에만 넣는다


class ReportDecisionAccepted(BaseModel):
    job: WorkflowJob
    item: BlockReport


def read_block_reports(
    db: AuthDatabase, user_id: str, *, instructor: bool = False,
    decided: bool | None = None, report_id: str | None = None,
) -> list[BlockReport]:
    rows = db.execute(
        """
        SELECT r.report_id AS id, r.event_id AS "eventId", r.thread_id AS "threadId",
            t.user_id AS "userId", learner.name AS "userName", t.course_id AS "courseId",
            original.safe_message AS question, r.reporter_reason AS "reporterReason",
            r.context_snapshot || jsonb_build_object('mode', original.mode,
                'examSessionId', original.exam_session_id, 'examQuestionId', original.exam_question_id) AS context,
            r.ai_classification AS "aiClassification",
            r.status, r.created_at AS "createdAt", r.exception_consumed_at AS "exceptionConsumedAt",
            jsonb_build_object('id', v.rule_id, 'version', v.version, 'name', v.name,
                'description', v.description) AS rule,
            CASE WHEN r.decided_at IS NOT NULL AND decider.user_id IS NOT NULL THEN jsonb_build_object(
                'action', coalesce(j.payload->>'action',
                    CASE r.status WHEN 'false_positive' THEN 'false_positive' WHEN 'upheld' THEN 'uphold' END),
                'reason', r.decision_reason, 'decidedBy', r.decided_by,
                'decidedByName', decider.name, 'decidedAt', r.decided_at
            ) END AS decision,
            CASE WHEN %s AND j.job_type IS NOT NULL THEN jsonb_build_object(
                'jobType', j.job_type, 'subjectId', j.subject_id, 'thread_id', j.thread_id,
                'status', j.status, 'attempts', j.attempts, 'lastError', j.last_error,
                'createdAt', j.created_at, 'updatedAt', j.updated_at
            ) END AS job,
            CASE WHEN %s AND rj.job_type IS NOT NULL THEN jsonb_build_object(
                'jobType', rj.job_type, 'subjectId', rj.subject_id, 'thread_id', rj.thread_id,
                'status', rj.status, 'attempts', rj.attempts, 'lastError', rj.last_error,
                'createdAt', rj.created_at, 'updatedAt', rj.updated_at
            ) END AS "rerunJob",
            rj.status AS rerun_job_status, rerun_turn.status AS rerun_turn_status,
            original.mode = 'exam' AND NOT EXISTS (
                SELECT 1 FROM exam_sessions s WHERE s.exam_session_id = original.exam_session_id
                    AND s.status = ANY(%s::text[])
            ) AS original_exam_open,
            EXISTS (
                SELECT 1 FROM exam_sessions s WHERE s.user_id = t.user_id AND s.status = 'in_progress'
            ) AS exam_in_progress,
            released.released_at AS "releasedAt", released.answer AS regenerated
        FROM block_reports r
        JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor' AND e.outcome = 'blocked'
        JOIN harness_rule_versions v ON v.rule_id = e.rule_id AND v.version = e.rule_version
        JOIN tutor_turns original ON original.turn_id = e.turn_id AND original.status = 'blocked'
        JOIN tutor_threads t ON t.thread_id = original.thread_id AND (e.user_id IS NULL OR t.user_id = e.user_id)
        JOIN users learner ON learner.user_id = t.user_id
        LEFT JOIN users decider ON decider.user_id = r.decided_by
        LEFT JOIN workflow_jobs j ON j.job_type = 'resume_block_report' AND j.subject_id = r.report_id
            AND j.thread_id = r.thread_id
        LEFT JOIN workflow_jobs rj ON rj.job_type = 'rerun_block_report' AND rj.subject_id = r.report_id
            AND rj.thread_id = r.thread_id
        LEFT JOIN tutor_turns rerun_turn ON rerun_turn.turn_id = r.regenerated_turn_id
        LEFT JOIN LATERAL (
            SELECT r.released_at, jsonb_build_object(
                'turnId', regenerated.turn_id, 'answer', regenerated.answer, 'citations', regenerated.citations,
                'request_id', regenerated.request_id, 'createdAt', regenerated.created_at
            ) AS answer
            FROM tutor_turns regenerated
            JOIN tutor_threads rt ON rt.thread_id = regenerated.thread_id
                AND rt.user_id = t.user_id AND rt.course_id = t.course_id
            WHERE regenerated.turn_id = r.regenerated_turn_id
                AND regenerated.answer IS NOT NULL AND regenerated.status = 'answered'
                AND r.status = 'false_positive' AND r.released_at <= now()
                AND (regenerated.exam_session_id IS NULL OR regenerated.exam_session_id = original.exam_session_id)
                AND (original.exam_session_id IS NULL OR EXISTS (
                    SELECT 1 FROM exam_sessions s WHERE s.exam_session_id = original.exam_session_id
                        AND s.user_id = t.user_id AND s.course_id = t.course_id AND s.status IN ('submitted', 'expired')
                ))
        ) released ON true
        WHERE CASE WHEN %s THEN EXISTS (
            SELECT 1 FROM course_memberships m WHERE m.user_id = %s AND m.course_id = t.course_id
        ) ELSE t.user_id = %s END
            AND (%s::text IS NULL OR r.report_id = %s)
            AND (%s::boolean IS NULL OR (r.decided_at IS NOT NULL) = %s)
        ORDER BY r.created_at DESC, r.report_id DESC
        """,
        (instructor, instructor, list(ENDED_STATUSES), instructor, user_id, user_id,
         report_id, report_id, decided, decided),
    ).fetchall()
    reports = []
    for row in rows:
        report = BlockReport.model_validate(row)
        report.rerun = _rerun_state(report, row)
        reports.append(report)
    if not instructor:
        for report in reports:
            # 시험 문항에 관한 AI 근거는 정답의 실마리가 될 수 있어 수강생에게 보이지 않는다
            if report.context.mode == "exam":
                report.aiClassification = None
    return reports


def _rerun_state(report: BlockReport, row: dict) -> RerunState | None:
    """오탐 확정이 아니면 None. 재생성 턴이 있으면 그 결과로, 없으면 시험과 작업 상태로 판단한다."""
    if report.status != "false_positive":
        return None
    turn = row["rerun_turn_status"]
    if turn == "answered":  # 공개 조건을 통과하지 못한 답변은 상태를 말하지 않는다
        return "released" if report.regenerated is not None else None
    if turn in ("not_found", "blocked"):
        return turn
    try:
        allowed, _ = regeneration_scope(report.rule.id, report.context.mode)
    except ValueError:  # 코드가 모르는 규칙은 재생성하지 않는다
        allowed = False
    if not allowed:
        return "not_allowed"
    if row["original_exam_open"]:
        return "waiting_exam"
    status = row["rerun_job_status"]
    if status == "needs_check":
        return "failed"
    # 진행 중인 시험이 있으면 워커가 미루고, 그 시험이 끝날 때 다시 등록한다
    if row["exam_in_progress"]:
        return "waiting_exam"
    if status in ("queued", "running", "retryable_failed"):
        return "running"
    # 작업이 결과 없이 끝났거나(계정·수강 확인 실패) 등록되지 않았다. 다시 실행되지 않는다
    return "failed"


def _safe_reason(reason: str, actor: User) -> str:
    reason = reason.strip()
    if not reason:
        raise ApiError(400, "EMPTY_REASON", "사유를 입력하세요.")
    return mask_secrets(mask_pii(reason, (actor.name,)).text)[0]


def create_block_report(
    db: AuthDatabase, learner: User, body: CreateBlockReport, request_id: str,
) -> BlockReport:
    context = db.execute(
        """
        SELECT original.mode, u.title AS "unitTitle", original.exam_session_id AS "examSessionId",
            original.exam_question_id AS "examQuestionId", q.prompt AS "examQuestionPrompt", s.rules AS "examRules"
        FROM harness_events e
        JOIN tutor_turns original ON original.turn_id = e.turn_id AND original.status = 'blocked'
        JOIN tutor_threads t ON t.thread_id = original.thread_id AND (e.user_id IS NULL OR t.user_id = e.user_id)
        LEFT JOIN units u ON u.unit_id = original.unit_id AND u.course_id = t.course_id
        LEFT JOIN exam_sessions s ON s.exam_session_id = original.exam_session_id
            AND s.user_id = t.user_id AND s.course_id = t.course_id
        LEFT JOIN exam_session_questions i ON i.exam_session_id = s.exam_session_id
            AND i.exam_question_id = original.exam_question_id
        LEFT JOIN questions q ON q.question_id = i.question_id
        WHERE e.event_id = %s AND t.user_id = %s AND e.feature = 'tutor' AND e.outcome = 'blocked'
        """,
        (body.eventId, learner.id),
    ).fetchone()
    if context is None:
        raise ApiError(404, "NOT_FOUND", "신고할 수 있는 차단 기록을 찾을 수 없습니다.")
    identifier = token_hex(16)
    safe_reason = _safe_reason(body.reason, learner)
    snapshot = ReportContext.model_validate(context).model_dump(exclude_none=True)
    row = db.execute(
        """
        INSERT INTO block_reports (report_id, event_id, thread_id, reporter_reason,
            context_snapshot, status, created_at)
        VALUES (%s, %s, %s, %s, %s, 'ai_reviewing', clock_timestamp())
        ON CONFLICT (event_id) DO NOTHING RETURNING report_id, thread_id, created_at
        """,
        (
            f"rpt-{identifier}", body.eventId, f"thr_report_{identifier}", safe_reason, Jsonb(snapshot),
        ),
    ).fetchone()
    if row is not None:
        db.execute(
            """
            INSERT INTO workflow_jobs (
                job_type, subject_id, thread_id, status, payload, request_id, created_at, updated_at
            )
            VALUES ('classify_block_report', %s, %s, 'queued', %s, %s, %s, %s)
            """,
            (row["report_id"], row["thread_id"], Jsonb({"eventId": body.eventId}), request_id,
             row["created_at"], row["created_at"]),
        )
    else:
        row = db.execute("SELECT report_id FROM block_reports WHERE event_id = %s", (body.eventId,)).fetchone()
    (report,) = read_block_reports(db, learner.id, report_id=row["report_id"])
    return report


def report_course(db: AuthDatabase, report_id: str) -> str:
    row = db.execute(
        """
        SELECT t.course_id FROM block_reports r
        JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor' AND e.outcome = 'blocked'
        JOIN tutor_turns o ON o.turn_id = e.turn_id AND o.status = 'blocked'
        JOIN tutor_threads t ON t.thread_id = o.thread_id AND (e.user_id IS NULL OR t.user_id = e.user_id)
        WHERE r.report_id = %s
        """,
        (report_id,),
    ).fetchone()
    if row is None:
        raise ApiError(404, "NOT_FOUND", "차단 신고를 찾을 수 없습니다.")
    return row["course_id"]


def decide_block_report(
    db: AuthDatabase, instructor: User, report_id: str, body: DecideBlockReport, request_id: str,
) -> ReportDecisionAccepted:
    report = db.execute(
        "SELECT thread_id, status, decided_at FROM block_reports WHERE report_id = %s FOR NO KEY UPDATE",
        (report_id,),
    ).fetchone()
    if report is None:
        raise ApiError(404, "NOT_FOUND", "차단 신고를 찾을 수 없습니다.")
    if report["decided_at"] is not None or report["status"] in ("false_positive", "upheld"):
        raise ApiError(409, "ALREADY_DECIDED", "이미 결정한 차단 신고입니다.")
    if report["status"] != "pending_instructor":
        raise ApiError(409, "REPORT_NOT_READY", "분류가 끝나면 차단 신고를 결정할 수 있습니다.")
    reason = _safe_reason(body.reason, instructor)
    decision = db.execute(
        """
        UPDATE block_reports SET decided_by = %s, decision_reason = %s, decided_at = clock_timestamp()
        WHERE report_id = %s RETURNING decided_at
        """,
        (instructor.id, reason, report_id),
    ).fetchone()
    db.execute(
        """
        INSERT INTO workflow_jobs (job_type, subject_id, thread_id, status, payload, request_id, created_at, updated_at)
        VALUES ('resume_block_report', %s, %s, 'queued', %s, %s, %s, %s)
        """,
        (report_id, report["thread_id"], Jsonb({"action": body.action}), request_id,
         decision["decided_at"], decision["decided_at"]),
    )
    (item,) = read_block_reports(db, instructor.id, instructor=True, report_id=report_id)
    return ReportDecisionAccepted(job=item.job, item=item)
