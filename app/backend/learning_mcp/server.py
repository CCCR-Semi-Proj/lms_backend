"""Streamable HTTP MCP server for authenticated learners."""

import os
from typing import Annotated

import psycopg
import uvicorn
from jwt import InvalidTokenError
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, StringConstraints
from starlette.requests import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.backend.assessment.expiry import SUBMIT_GRACE
from app.backend.auth.accounts import use_auth_schema
from app.backend.auth.security import read_access_token
from app.backend.hitl.resume import ResumeDataError, resume_appeal
from app.backend.learning.router import read_unit_summaries

CourseId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00]+$")]
# 시간이 끝난 시험은 서버가 곧 닫으므로(app.backend.assessment.expiry) 진행 중으로 보지 않는다
IN_PROGRESS_EXAM = (
    "SELECT 1 FROM exam_sessions WHERE user_id = %s AND status = 'in_progress' AND ends_at + %s > clock_timestamp()"
)


class CompletedUnit(BaseModel):
    unitId: str
    title: str
    sortOrder: int


class CompletedUnits(BaseModel):
    courseId: str
    units: list[CompletedUnit]


class GradedItem(BaseModel):
    rubricId: str
    criterion: str
    points: float
    earned: float


class Attempt(BaseModel):
    attemptId: str
    unitId: str
    unitTitle: str
    submittedAt: str
    totalScore: float
    maxScore: float
    finalScore: float
    gradedItems: list[GradedItem]


class RecentAttempts(BaseModel):
    courseId: str
    attempts: list[Attempt]


class PublicRubric(BaseModel):
    rubricId: str
    criterion: str
    points: float


class PublicQuestion(BaseModel):
    questionId: str
    unitId: str
    questionType: str
    prompt: str
    difficulty: str | None
    maxScore: float
    choices: list[str] | None
    rubric: list[PublicRubric] | None


class Questions(BaseModel):
    courseId: str
    unitId: str
    questions: list[PublicQuestion]


class AppealAttempt(BaseModel):
    appealId: str
    status: str
    courseId: str
    question: PublicQuestion
    answer: str
    reason: str
    totalScore: float
    maxScore: float
    finalScore: float
    gradedItems: list[GradedItem]


class AppealCorrection(BaseModel):
    appealId: str
    status: str
    finalScore: float


def bearer_token(headers) -> str:
    values = headers.getlist("authorization")
    if len(values) != 1:
        raise InvalidTokenError("Missing or ambiguous bearer token")
    scheme, separator, token = values[0].partition(" ")
    if not separator or scheme.lower() != "bearer" or not token or token.strip() != token:
        raise InvalidTokenError("Invalid bearer token")
    return token


def create_server() -> MCPServer:
    server = MCPServer("lms-learning-history")

    def identity(db: psycopg.Connection, ctx: Context) -> tuple[str, str]:
        try:
            if ctx.headers is None:
                raise InvalidTokenError("HTTP authorization required")
            user_id = read_access_token(bearer_token(ctx.headers))
        except InvalidTokenError:
            raise ToolError("INVALID_TOKEN: 인증이 필요합니다.") from None
        use_auth_schema(db)
        # Serialize with exam start and account changes during the read.
        user = db.execute(
            "SELECT active, role FROM users WHERE user_id = %s FOR NO KEY UPDATE", (user_id,),
        ).fetchone()
        if user is None or not user["active"]:
            raise ToolError("INVALID_TOKEN: 인증이 필요합니다.")
        return user_id, user["role"]

    def authorize(db: psycopg.Connection, course_id: str, ctx: Context, *, check_exam: bool = False) -> str:
        user_id, role = identity(db, ctx)
        if role != "learner":
            raise ToolError("FORBIDDEN_ROLE: 수강생만 사용할 수 있습니다.")
        membership = db.execute(
            "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
            (user_id, course_id),
        ).fetchone()
        if membership is None:
            raise ToolError("FORBIDDEN_COURSE: 수강 중인 과목만 조회할 수 있습니다.")
        if check_exam and db.execute(
            IN_PROGRESS_EXAM, (user_id, SUBMIT_GRACE),
        ).fetchone():
            raise ToolError("EXAM_IN_PROGRESS: 시험 중에는 답안 기록을 조회할 수 없습니다.")
        return user_id

    @server.tool(name="learning_history_get_completed_units")
    def completed_units(course_id: CourseId, ctx: Context) -> CompletedUnits:
        """List the authenticated learner's completed units for an enrolled course."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id = authorize(db, course_id, ctx)
                rows = read_unit_summaries(db, user_id, course_id)
                return CompletedUnits(courseId=course_id, units=[
                    CompletedUnit(unitId=row["id"], title=row["title"], sortOrder=row["sortOrder"])
                    for row in rows if row["id"] is not None and row["completed"]
                ])
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 학습 이력을 조회할 수 없습니다.") from None

    @server.tool(name="learning_history_get_recent_attempts")
    def recent_attempts(
        course_id: CourseId, ctx: Context, limit: Annotated[int, Field(strict=True, ge=1, le=50)] = 10,
    ) -> RecentAttempts:
        """List the learner's recent submitted essay grading items, excluding answer text."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id = authorize(db, course_id, ctx, check_exam=True)
                rows = db.execute(
                    """
                    SELECT a.attempt_id, u.unit_id, u.title, a.submitted_at,
                        a.total_score, a.max_score, a.final_score, a.graded_items
                    FROM quiz_attempts a
                    JOIN unit_quiz_sessions s ON s.session_id = a.session_id AND s.user_id = a.user_id
                    JOIN units u ON u.unit_id = s.unit_id
                    JOIN questions q ON q.question_id = a.question_id AND q.unit_id = s.unit_id
                    WHERE a.user_id = %s AND u.course_id = %s AND s.submitted_at IS NOT NULL
                        AND q.question_type = 'essay' AND a.graded_items IS NOT NULL
                    ORDER BY a.submitted_at DESC, a.attempt_id DESC LIMIT %s
                    """,
                    (user_id, course_id, limit),
                ).fetchall()
                return RecentAttempts(courseId=course_id, attempts=[
                    Attempt(
                        attemptId=row["attempt_id"], unitId=row["unit_id"], unitTitle=row["title"],
                        submittedAt=row["submitted_at"].isoformat(), totalScore=row["total_score"],
                        maxScore=row["max_score"], finalScore=row["final_score"],
                        gradedItems=[GradedItem.model_validate(item) for item in row["graded_items"]],
                    )
                    for row in rows
                ])
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 채점 결과를 조회할 수 없습니다.") from None

    @server.tool(name="question_bank_get_questions")
    def questions(
        course_id: CourseId, unit_id: CourseId, ctx: Context,
        limit: Annotated[int, Field(strict=True, ge=1, le=20)] = 10,
    ) -> Questions:
        """List active questions for an authenticated learner's completed unit."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id = authorize(db, course_id, ctx, check_exam=True)
                rows = read_unit_summaries(db, user_id, course_id, unit_id)
                if not rows or rows[0]["id"] is None or not rows[0]["completed"]:
                    raise ToolError("UNIT_NOT_COMPLETED: 완료한 단원만 조회할 수 있습니다.")
                found = db.execute(
                    """
                    SELECT question_id, unit_id, question_type, prompt, difficulty, max_score, choices, rubric
                    FROM questions WHERE unit_id = %s AND is_active
                    ORDER BY question_id LIMIT %s
                    """,
                    (unit_id, limit),
                ).fetchall()
                return Questions(courseId=course_id, unitId=unit_id, questions=[
                    PublicQuestion(
                        questionId=row["question_id"], unitId=row["unit_id"], questionType=row["question_type"],
                        prompt=row["prompt"], difficulty=row["difficulty"], maxScore=row["max_score"],
                        choices=row["choices"],
                        rubric=[PublicRubric.model_validate(item) for item in row["rubric"]] if row["rubric"] else None,
                    ) for row in found
                ])
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 문항을 조회할 수 없습니다.") from None

    @server.tool(name="grade_get_appeal_attempt")
    def appeal_attempt(appeal_id: CourseId, ctx: Context) -> AppealAttempt:
        """Read an appeal's submitted essay and grading, scoped to its owner or assigned-course instructor."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id, role = identity(db, ctx)
                if role not in ("learner", "instructor"):
                    raise ToolError("FORBIDDEN_ROLE: 수강생 또는 강사만 사용할 수 있습니다.")
                if role == "learner" and db.execute(
                    IN_PROGRESS_EXAM, (user_id, SUBMIT_GRACE),
                ).fetchone():
                    raise ToolError("EXAM_IN_PROGRESS: 시험 중에는 답안 기록을 조회할 수 없습니다.")
                row = db.execute(
                    """
                    SELECT p.appeal_id, p.status, p.reason, u.course_id, q.question_id, q.unit_id,
                        q.question_type, q.prompt, q.difficulty, q.max_score AS question_max_score,
                        q.rubric, a.answer, a.total_score, a.max_score, a.final_score, a.graded_items
                    FROM appeals p JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
                    JOIN unit_quiz_sessions s ON s.session_id = a.session_id AND s.user_id = a.user_id
                    JOIN questions q ON q.question_id = a.question_id AND q.unit_id = s.unit_id
                    JOIN units u ON u.unit_id = q.unit_id
                    WHERE p.appeal_id = %s AND q.question_type = 'essay' AND s.submitted_at IS NOT NULL
                      AND ((%s = 'learner' AND a.user_id = %s AND EXISTS (
                               SELECT 1 FROM course_memberships m WHERE m.user_id = %s AND m.course_id = u.course_id))
                           OR (%s = 'instructor' AND EXISTS (
                               SELECT 1 FROM course_memberships m WHERE m.user_id = %s AND m.course_id = u.course_id)))
                    """,
                    (appeal_id, role, user_id, user_id, role, user_id),
                ).fetchone()
                if row is None:
                    raise ToolError("NOT_FOUND: 이의신청을 찾을 수 없습니다.")
                return AppealAttempt(
                    appealId=row["appeal_id"], status=row["status"], courseId=row["course_id"],
                    question=PublicQuestion(
                        questionId=row["question_id"], unitId=row["unit_id"], questionType=row["question_type"],
                        prompt=row["prompt"], difficulty=row["difficulty"], maxScore=row["question_max_score"],
                        choices=None, rubric=[PublicRubric.model_validate(item) for item in row["rubric"]],
                    ),
                    answer=row["answer"], reason=row["reason"], totalScore=row["total_score"],
                    maxScore=row["max_score"], finalScore=row["final_score"],
                    gradedItems=[GradedItem.model_validate(item) for item in row["graded_items"]],
                )
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 이의신청을 조회할 수 없습니다.") from None

    @server.tool(name="grade_apply_appeal_correction")
    def apply_appeal_correction(appeal_id: CourseId, ctx: Context) -> AppealCorrection:
        """Apply the score the assigned instructor already recorded when approving an appeal. Runs once per appeal."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id, role = identity(db, ctx)
                if role != "instructor":
                    raise ToolError("FORBIDDEN_ROLE: 강사만 사용할 수 있습니다.")
                # 점수는 인자로 받지 않는다. 강사가 승인 API로 기록한 결정만 반영한다
                job = db.execute(
                    """
                    SELECT j.job_type, j.subject_id, j.thread_id, j.payload, j.request_id
                    FROM workflow_jobs j JOIN appeals p ON p.appeal_id = j.subject_id
                    JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
                    JOIN questions q ON q.question_id = a.question_id
                    JOIN units u ON u.unit_id = q.unit_id
                    JOIN course_memberships m ON m.course_id = u.course_id AND m.user_id = %s
                    WHERE j.job_type = 'resume_appeal' AND j.subject_id = %s AND p.decided_by = %s
                        AND j.payload->>'action' = 'correct'
                    """,
                    (user_id, appeal_id, user_id),
                ).fetchone()
                if job is None:
                    raise ToolError("NOT_APPROVED: 본인이 정정을 승인한 담당 과목의 신청이 아닙니다.")
                try:
                    resume_appeal(db, job)
                except ResumeDataError as exc:
                    raise ToolError(f"INVALID_DECISION: {exc}") from None
                row = db.execute(
                    """
                    SELECT p.status, a.final_score FROM appeals p
                    JOIN quiz_attempts a ON a.attempt_id = p.attempt_id WHERE p.appeal_id = %s
                    """,
                    (appeal_id,),
                ).fetchone()
                return AppealCorrection(appealId=appeal_id, status=row["status"], finalScore=row["final_score"])
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 점수를 정정할 수 없습니다.") from None

    return server


def create_app():
    server = create_server()
    hosts = os.environ.get(
        "LMS_MCP_ALLOWED_HOSTS",
        "127.0.0.1:*,localhost:*,mcp,mcp:*,mcp.lms,mcp.lms:*,mcp.lms.svc,mcp.lms.svc:*,mcp.lms.svc.cluster.local,mcp.lms.svc.cluster.local:*",
    )
    allowed_hosts = [host.strip() for host in hosts.split(",") if host.strip()]
    if not allowed_hosts:
        raise ValueError("LMS_MCP_ALLOWED_HOSTS must contain at least one host")
    app = server.streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=allowed_hosts, allowed_origins=[],
        ),
    )

    async def health(request: Request):
        return JSONResponse({"status": "ok"})

    async def ready(request: Request):
        try:
            with psycopg.connect(connect_timeout=2, options="-c statement_timeout=2000", autocommit=True) as db:
                db.execute("SELECT 1")
        except psycopg.Error:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ok"})

    app.routes.extend([Route("/healthz", health), Route("/readyz", ready)])

    async def authenticate(request: Request, call_next):
        if request.url.path in ("/healthz", "/readyz"):
            return await call_next(request)
        try:
            read_access_token(bearer_token(request.headers))
        except InvalidTokenError:
            return JSONResponse(
                {"error": "INVALID_TOKEN"}, status_code=401, headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=authenticate)
    return app


app = create_app()


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=8080)


if __name__ == "__main__":
    main()
