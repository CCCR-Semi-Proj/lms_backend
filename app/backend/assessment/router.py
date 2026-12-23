from secrets import token_hex
from typing import Annotated

from fastapi import APIRouter, Path, Request

from app.backend.assessment.history import list_attempts, list_session_summaries, read_session
from app.backend.assessment.schemas import (
    QuizAttempt,
    QuizSessionSummary,
    SubmittedUnitQuizSession,
    SubmitQuiz,
    UnitQuizSession,
)
from app.backend.assessment.submission import submit_session
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute
from app.backend.learning.router import Learner, read_unit_summaries, reject_unenrolled

router = APIRouter(
    tags=["assessment"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


@router.post(
    "/units/{unitId}/quiz-sessions",
    response_model=UnitQuizSession,
    response_model_exclude_none=True,
    responses={404: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}},
)
def start_quiz_session(
    unit_id: Annotated[str, Path(alias="unitId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
) -> UnitQuizSession:
    # Hold the unit steady while checking completion against the current sections.
    unit = db.execute(
        "SELECT course_id, title FROM units WHERE unit_id = %s AND is_active FOR SHARE",
        (unit_id,),
    ).fetchone()
    if unit is None:
        raise ApiError(404, "NOT_FOUND", "단원을 찾을 수 없습니다.")

    course_id = unit["course_id"]
    # Lock the learner's membership while allocating the next round number.
    membership = db.execute(
        "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR NO KEY UPDATE",
        (learner.id, course_id),
    ).fetchone()
    if membership is None:
        reject_unenrolled(db, learner, request, "unit", unit_id)

    (summary,) = read_unit_summaries(db, learner.id, course_id, unit_id)
    if not summary["completed"]:
        raise ApiError(409, "UNIT_NOT_COMPLETED", "단원을 완료하면 문제를 풀 수 있습니다.")

    questions = db.execute(
        """
        SELECT q.question_id AS id, q.question_type AS "questionType", q.prompt, q.difficulty,
            q.max_score AS "maxScore", q.source_refs AS "sourceRefs", q.choices, q.rubric
        FROM questions q
        WHERE q.unit_id = %s AND q.is_active
        ORDER BY EXISTS (
            SELECT 1 FROM quiz_attempts a
            WHERE a.user_id = %s AND a.question_id = q.question_id AND a.final_score = a.max_score
        ), random()
        LIMIT 20
        """,
        (unit_id, learner.id),
    ).fetchall()
    if not questions:
        raise ApiError(404, "NO_QUESTION", "이 단원에 출제할 문항이 없습니다.")

    session_id = f"ses-{token_hex(16)}"
    session = db.execute(
        """
        INSERT INTO unit_quiz_sessions (session_id, user_id, unit_id, round_no, started_at)
        SELECT %s, %s, %s, coalesce(max(round_no), 0) + 1, clock_timestamp()
        FROM unit_quiz_sessions WHERE user_id = %s AND unit_id = %s
        RETURNING round_no AS "roundNo", started_at AS "startedAt"
        """,
        (session_id, learner.id, unit_id, learner.id, unit_id),
    ).fetchone()

    db.execute(
        """
        INSERT INTO unit_quiz_session_items (session_id, position, question_id)
        SELECT %s, position, question_id
        FROM unnest(%s::text[]) WITH ORDINALITY AS picked(question_id, position)
        """,
        (session_id, [question["id"] for question in questions]),
    )

    result = UnitQuizSession.model_validate({
        **session,
        "id": session_id,
        "courseId": course_id,
        "unitId": unit_id,
        "unitTitle": unit["title"],
        "items": [
            {
                "position": position,
                "question": {**question, "unitId": unit_id, "unitTitle": unit["title"]},
            }
            for position, question in enumerate(questions, start=1)
        ],
    })
    db.commit()
    return result


@router.get("/quiz-sessions", response_model=list[QuizSessionSummary], response_model_exclude_none=True)
def list_quiz_sessions(learner: Learner, db: AuthDatabase) -> list[QuizSessionSummary]:
    return list_session_summaries(db, learner.id)


@router.get(
    "/quiz-sessions/{sessionId}",
    response_model=SubmittedUnitQuizSession | UnitQuizSession,
    response_model_exclude_none=True,
    responses={404: {"model": ApiErrorBody}},
)
def get_quiz_session(
    session_id: Annotated[str, Path(alias="sessionId")],
    learner: Learner,
    db: AuthDatabase,
) -> SubmittedUnitQuizSession | UnitQuizSession:
    session = read_session(db, learner.id, session_id)
    if session is None:
        raise ApiError(404, "NOT_FOUND", "회차를 찾을 수 없습니다.")
    return session


@router.post(
    "/quiz-sessions/{sessionId}/submit",
    response_model=SubmittedUnitQuizSession,
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409, 503)},
)
def submit_quiz_session(
    session_id: Annotated[str, Path(alias="sessionId")],
    body: SubmitQuiz,
    learner: Learner,
    db: AuthDatabase,
) -> SubmittedUnitQuizSession:
    return submit_session(db, learner.id, session_id, body.answers)


@router.get("/quiz-attempts", response_model=list[QuizAttempt], response_model_exclude_none=True)
def list_quiz_attempts(learner: Learner, db: AuthDatabase) -> list[QuizAttempt]:
    return list_attempts(db, learner.id)
