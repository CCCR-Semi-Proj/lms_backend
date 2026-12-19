from datetime import datetime
from secrets import token_hex
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, StrictBool, StringConstraints

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import unauthorized
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute
from app.backend.learning.router import Learner, reject_unenrolled

EXAM_RULES = (
    "시험 중 AI 튜터는 용어·개념 설명만 허용합니다. "
    "문항의 정답, 보기 번호, 문항이 직접 묻는 용어의 정의는 답하지 않습니다."
)

router = APIRouter(
    prefix="/exams/sessions",
    tags=["assessment"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


class CameraReadiness(BaseModel):
    ready: StrictBool = False


class StartExam(BaseModel):
    courseId: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$")]
    camera: CameraReadiness | None = None


class ExamQuestion(BaseModel):
    examQuestionId: str
    sortOrder: int
    prompt: str
    choices: list[str]


class ExamSession(BaseModel):
    examSessionId: str
    courseId: str
    userId: str
    title: str
    rules: str
    questions: list[ExamQuestion]
    status: Literal["in_progress"]
    startedAt: datetime
    endsAt: datetime


def find_current_exam(db: AuthDatabase, learner: User, request: Request) -> ExamSession | None:
    row = db.execute(
        """
        SELECT e.exam_session_id AS "examSessionId", e.course_id AS "courseId", e.user_id AS "userId",
            e.title, e.rules, e.status, e.started_at AS "startedAt", e.ends_at AS "endsAt",
            m.user_id IS NOT NULL AS enrolled,
            coalesce(
                jsonb_agg(jsonb_build_object(
                    'examQuestionId', i.exam_question_id, 'sortOrder', i.sort_order,
                    'prompt', q.prompt, 'choices', q.choices
                ) ORDER BY i.sort_order) FILTER (WHERE i.exam_question_id IS NOT NULL),
                '[]'::jsonb
            ) AS questions
        FROM exam_sessions e
        LEFT JOIN course_memberships m ON m.user_id = e.user_id AND m.course_id = e.course_id
        LEFT JOIN exam_session_questions i ON i.exam_session_id = e.exam_session_id AND m.user_id IS NOT NULL
        LEFT JOIN questions q ON q.question_id = i.question_id
        WHERE e.user_id = %s AND e.status = 'in_progress'
        GROUP BY e.exam_session_id, m.user_id
        """,
        (learner.id,),
    ).fetchone()
    if row is None:
        return None
    if not row["enrolled"]:
        reject_unenrolled(db, learner, request, "course", row["courseId"])
    return ExamSession.model_validate(row)


@router.get("/current", response_model=ExamSession | None)
def current_exam(learner: Learner, db: AuthDatabase, request: Request) -> ExamSession | None:
    return find_current_exam(db, learner, request)


@router.post("", response_model=ExamSession, responses={404: {"model": ApiErrorBody}, 412: {"model": ApiErrorBody}})
def start_exam(body: StartExam, learner: Learner, db: AuthDatabase, request: Request) -> ExamSession:
    # Starts are serialized per learner, including requests for different courses.
    account = db.execute(
        "SELECT active, role FROM users WHERE user_id = %s FOR NO KEY UPDATE",
        (learner.id,),
    ).fetchone()
    if account is None or not account["active"]:
        raise unauthorized()
    if account["role"] != "learner":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 기능은 수강생만 사용할 수 있습니다.")

    course = db.execute(
        """
        SELECT c.title FROM course_memberships m JOIN courses c USING (course_id)
        WHERE m.user_id = %s AND m.course_id = %s
        FOR KEY SHARE OF m
        """,
        (learner.id, body.courseId),
    ).fetchone()
    if course is None:
        reject_unenrolled(db, learner, request, "course", body.courseId)
    if body.camera is None or not body.camera.ready:
        raise ApiError(412, "CAMERA_REQUIRED", "카메라를 연결하고 준비 상태를 확인한 뒤 시험을 시작하세요.")

    existing = find_current_exam(db, learner, request)
    if existing is not None:
        db.commit()
        return existing

    questions = db.execute(
        """
        SELECT q.question_id FROM questions q JOIN units u USING (unit_id)
        WHERE u.course_id = %s AND q.question_type = 'mcq' AND q.is_active
        ORDER BY random()
        LIMIT 10
        """,
        (body.courseId,),
    ).fetchall()
    if not questions:
        raise ApiError(404, "NO_QUESTION", "이 과목에 출제할 시험 문항이 없습니다.")

    exam_id = f"exs-{token_hex(16)}"
    started = db.execute(
        """
        WITH timing AS (SELECT clock_timestamp() AS started_at)
        INSERT INTO exam_sessions (exam_session_id, user_id, course_id, title, rules, status, started_at, ends_at)
        SELECT %s, %s, %s, %s, %s, 'in_progress', started_at, started_at + interval '20 minutes' FROM timing
        RETURNING started_at
        """,
        (exam_id, learner.id, body.courseId, f"{course['title']} 모의시험", EXAM_RULES),
    ).fetchone()
    db.execute(
        """
        INSERT INTO exam_session_questions (exam_session_id, exam_question_id, question_id, sort_order)
        SELECT %s, 'eq-' || lpad(position::text, 2, '0'), question_id, position
        FROM unnest(%s::text[]) WITH ORDINALITY AS picked(question_id, position)
        """,
        (exam_id, [item["question_id"] for item in questions]),
    )
    db.execute(
        "INSERT INTO vision_sessions (exam_session_id, opened_at) VALUES (%s, %s)",
        (exam_id, started["started_at"]),
    )

    result = find_current_exam(db, learner, request)
    if result is None:
        raise RuntimeError("Saved exam did not produce a current session")
    db.commit()
    return result
