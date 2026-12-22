"""Stdio MCP server bound to one authenticated learner's access token."""

import os
from typing import Annotated

import psycopg
from jwt import InvalidTokenError
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, StringConstraints

from app.backend.auth.accounts import use_auth_schema
from app.backend.auth.security import read_access_token
from app.backend.learning.router import read_unit_summaries

CourseId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00]+$")]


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


def create_server(access_token: str) -> MCPServer:
    server = MCPServer("lms-learning-history")

    def authorize(db: psycopg.Connection, course_id: str, *, check_exam: bool = False) -> str:
        try:
            user_id = read_access_token(access_token)
        except InvalidTokenError:
            raise ToolError("INVALID_TOKEN: 인증이 필요합니다.") from None
        use_auth_schema(db)
        # Serialize with exam start and account changes during the read.
        user = db.execute(
            "SELECT active, role FROM users WHERE user_id = %s FOR NO KEY UPDATE", (user_id,),
        ).fetchone()
        if user is None or not user["active"]:
            raise ToolError("INVALID_TOKEN: 인증이 필요합니다.")
        if user["role"] != "learner":
            raise ToolError("FORBIDDEN_ROLE: 수강생만 사용할 수 있습니다.")
        membership = db.execute(
            "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
            (user_id, course_id),
        ).fetchone()
        if membership is None:
            raise ToolError("FORBIDDEN_COURSE: 수강 중인 과목만 조회할 수 있습니다.")
        if check_exam and db.execute(
            "SELECT 1 FROM exam_sessions WHERE user_id = %s AND status = 'in_progress'", (user_id,),
        ).fetchone():
            raise ToolError("EXAM_IN_PROGRESS: 시험 중에는 답안 기록을 조회할 수 없습니다.")
        return user_id

    @server.tool(name="learning_history_get_completed_units")
    def completed_units(course_id: CourseId) -> CompletedUnits:
        """List the authenticated learner's completed units for an enrolled course."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id = authorize(db, course_id)
                rows = read_unit_summaries(db, user_id, course_id)
                return CompletedUnits(courseId=course_id, units=[
                    CompletedUnit(unitId=row["id"], title=row["title"], sortOrder=row["sortOrder"])
                    for row in rows if row["id"] is not None and row["completed"]
                ])
        except psycopg.Error:
            raise ToolError("DATA_UNAVAILABLE: 학습 이력을 조회할 수 없습니다.") from None

    @server.tool(name="learning_history_get_recent_attempts")
    def recent_attempts(
        course_id: CourseId, limit: Annotated[int, Field(strict=True, ge=1, le=50)] = 10,
    ) -> RecentAttempts:
        """List the learner's recent submitted essay grading items, excluding answer text."""
        try:
            with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
                user_id = authorize(db, course_id, check_exam=True)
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

    return server


def main() -> None:
    # Remove the token from the process environment after binding it to this session.
    token = os.environ.pop("LMS_MCP_ACCESS_TOKEN", "")
    if not token:
        raise SystemExit("LMS_MCP_ACCESS_TOKEN is required")
    create_server(token).run(transport="stdio")


if __name__ == "__main__":
    main()
