from datetime import datetime
from typing import Literal

from fastapi import Request
from pydantic import BaseModel, Field, StrictInt

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.errors import ApiError
from app.backend.learning.router import reject_unenrolled


class SubmitExam(BaseModel):
    answers: dict[str, StrictInt] = Field(default_factory=dict)


class ExamResultItem(BaseModel):
    examQuestionId: str
    questionId: str
    prompt: str
    choices: list[str]
    chosenChoice: int | None = None
    correctChoice: int
    explanation: str


class ReleasedAnswer(BaseModel):
    reportId: str
    question: str
    answer: str


# 시험이 끝난 시험: 직접 제출했거나(submitted) 제출 없이 시간이 끝났다(expired)
ENDED_STATUSES = ("submitted", "expired")


class ExamResult(BaseModel):
    examSessionId: str
    status: Literal["submitted", "expired"]
    score: int
    total: int
    items: list[ExamResultItem]
    releasedAnswers: list[ReleasedAnswer]


class ExamSummary(BaseModel):
    examSessionId: str
    courseId: str
    title: str
    status: Literal["submitted", "expired"]
    startedAt: datetime
    endsAt: datetime
    submittedAt: datetime | None = None
    score: int
    total: int


def list_ended_exams(db: AuthDatabase, user_id: str, course_id: str | None = None) -> list[ExamSummary]:
    """학습자의 끝난 시험을 최신순으로 돌려준다. 결과 API처럼 지금 수강 중인 과목의 시험만 포함한다."""
    rows = db.execute(
        """
        SELECT e.exam_session_id AS "examSessionId", e.course_id AS "courseId", e.title, e.status,
            e.started_at AS "startedAt", e.ends_at AS "endsAt", e.submitted_at AS "submittedAt",
            count(i.exam_question_id) AS total,
            count(a.exam_question_id) FILTER (WHERE a.chosen_choice = q.correct_choice) AS score
        FROM exam_sessions e
        JOIN course_memberships m ON m.user_id = e.user_id AND m.course_id = e.course_id
        LEFT JOIN exam_session_questions i ON i.exam_session_id = e.exam_session_id
        LEFT JOIN questions q ON q.question_id = i.question_id
        LEFT JOIN exam_answers a
            ON a.exam_session_id = i.exam_session_id AND a.exam_question_id = i.exam_question_id
        WHERE e.user_id = %s AND e.status = ANY(%s::text[]) AND (%s::text IS NULL OR e.course_id = %s)
        GROUP BY e.exam_session_id
        ORDER BY e.started_at DESC, e.exam_session_id DESC
        """,
        (user_id, list(ENDED_STATUSES), course_id, course_id),
    ).fetchall()
    return [ExamSummary.model_validate(row) for row in rows]


def require_owned_exam(
    db: AuthDatabase, learner: User, request: Request, exam_id: str, *, for_submission: bool = False,
) -> dict:
    session_lock = "FOR NO KEY UPDATE" if for_submission else ""
    exam = db.execute(
        f"""
        SELECT course_id, status, started_at FROM exam_sessions
        WHERE exam_session_id = %s AND user_id = %s {session_lock}
        """,
        (exam_id, learner.id),
    ).fetchone()
    if exam is None:
        raise ApiError(404, "NOT_FOUND", "시험 세션을 찾을 수 없습니다.")

    request.state.exam_session_id = exam_id
    membership_lock = "FOR KEY SHARE" if for_submission else ""
    membership = db.execute(
        f"SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s {membership_lock}",
        (learner.id, exam["course_id"]),
    ).fetchone()
    if membership is None:
        reject_unenrolled(db, learner, request, "course", exam["course_id"])
    return exam


def read_exam_result(db: AuthDatabase, exam_id: str, user_id: str) -> ExamResult:
    status = db.execute(
        "SELECT status FROM exam_sessions WHERE exam_session_id = %s AND user_id = %s", (exam_id, user_id),
    ).fetchone()["status"]
    rows = db.execute(
        """
        SELECT i.exam_question_id AS "examQuestionId", i.question_id AS "questionId", q.prompt, q.choices,
            a.chosen_choice AS "chosenChoice", q.correct_choice AS "correctChoice", q.explanation
        FROM exam_sessions e
        JOIN exam_session_questions i ON i.exam_session_id = e.exam_session_id
        JOIN questions q ON q.question_id = i.question_id
        LEFT JOIN exam_answers a
            ON a.exam_session_id = i.exam_session_id AND a.exam_question_id = i.exam_question_id
        WHERE e.exam_session_id = %s AND e.user_id = %s AND e.status = ANY(%s::text[])
        ORDER BY i.sort_order
        """,
        (exam_id, user_id, list(ENDED_STATUSES)),
    ).fetchall()
    released = db.execute(
        """
        SELECT r.report_id AS "reportId", original.safe_message AS question, regenerated.answer
        FROM exam_sessions e
        JOIN tutor_turns original ON original.exam_session_id = e.exam_session_id
        JOIN tutor_threads original_thread ON original_thread.thread_id = original.thread_id
            AND original_thread.user_id = e.user_id AND original_thread.course_id = e.course_id
        JOIN harness_events event ON event.turn_id = original.turn_id AND event.outcome = 'blocked'
        JOIN block_reports r ON r.event_id = event.event_id
        JOIN tutor_turns regenerated ON regenerated.turn_id = r.regenerated_turn_id
        JOIN tutor_threads regenerated_thread ON regenerated_thread.thread_id = regenerated.thread_id
            AND regenerated_thread.user_id = e.user_id AND regenerated_thread.course_id = e.course_id
        WHERE e.exam_session_id = %s AND e.user_id = %s AND e.status = ANY(%s::text[])
            AND r.status = 'false_positive' AND r.released_at <= now()
            AND regenerated.status = 'answered' AND regenerated.answer IS NOT NULL
            AND (regenerated.exam_session_id IS NULL OR regenerated.exam_session_id = e.exam_session_id)
        ORDER BY r.released_at, r.report_id
        """,
        (exam_id, user_id, list(ENDED_STATUSES)),
    ).fetchall()
    return ExamResult.model_validate({
        "examSessionId": exam_id,
        "status": status,
        "score": sum(row["chosenChoice"] is not None and row["chosenChoice"] == row["correctChoice"] for row in rows),
        "total": len(rows),
        "items": rows,
        "releasedAnswers": released,
    })


def save_exam_submission(db: AuthDatabase, exam_id: str, answers: dict[str, int]) -> None:
    questions = {
        row["exam_question_id"]: row["choice_count"]
        for row in db.execute(
            """
            SELECT i.exam_question_id, jsonb_array_length(q.choices) AS choice_count
            FROM exam_session_questions i JOIN questions q USING (question_id)
            WHERE i.exam_session_id = %s
            """,
            (exam_id,),
        ).fetchall()
    }
    for question_id, choice in answers.items():
        choice_count = questions.get(question_id)
        if choice_count is None:
            raise ApiError(400, "INVALID_EXAM_QUESTION", "이 시험에 출제된 문항이 아닙니다.")
        if not 0 <= choice < choice_count:
            raise ApiError(400, "INVALID_CHOICE", "보기 번호가 범위를 벗어났습니다.")

    if answers:
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO exam_answers (exam_session_id, exam_question_id, chosen_choice) VALUES (%s, %s, %s)",
                [(exam_id, question_id, choice) for question_id, choice in answers.items()],
            )
    exam = db.execute(
        """
        UPDATE exam_sessions SET status = 'submitted', submitted_at = greatest(started_at, clock_timestamp())
        WHERE exam_session_id = %s
        RETURNING started_at, submitted_at
        """,
        (exam_id,),
    ).fetchone()
    db.execute(
        """
        INSERT INTO vision_sessions (exam_session_id, opened_at, closed_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (exam_session_id) DO UPDATE SET closed_at = coalesce(
            vision_sessions.closed_at, greatest(vision_sessions.opened_at, EXCLUDED.closed_at)
        )
        """,
        (exam_id, exam["started_at"], exam["submitted_at"]),
    )
