from datetime import datetime
from secrets import token_hex
from typing import Annotated, Literal

from fastapi import APIRouter, Path, Query, Request
from pydantic import BaseModel, StrictBool, StringConstraints

from app.ai.fp_judge.rerun_job import enqueue_reruns_after_exam
from app.backend.assessment.exam_results import (
    ENDED_STATUSES,
    ExamResult,
    ExamSummary,
    SubmitExam,
    list_ended_exams,
    read_exam_result,
    require_owned_exam,
    save_exam_submission,
)
from app.backend.assessment.expiry import EXAM_DURATION, expire_overdue_exams
from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import unauthorized
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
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
    # 시간이 끝난 시험은 진행 중으로 돌려주지 않는다. 닫은 기록은 요청이 끝날 때 함께 저장된다
    expire_overdue_exams(db, learner.id)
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
    request.state.exam_session_id = row["examSessionId"]
    if not row["enrolled"]:
        reject_unenrolled(db, learner, request, "course", row["courseId"])
    return ExamSession.model_validate(row)


@router.get("", response_model=list[ExamSummary])
def list_exams(
    learner: Learner,
    db: AuthDatabase,
    course_id: Annotated[str | None, Query(alias="courseId", min_length=1)] = None,
) -> list[ExamSummary]:
    """끝난 모의시험 목록(최신순). 문항별 결과는 GET /exams/sessions/{examSessionId}/result로 본다."""
    expire_overdue_exams(db, learner.id)  # 방금 시간이 끝난 시험도 목록에 나오게 한다
    return list_ended_exams(db, learner.id, course_id)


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
        WHERE u.course_id = %s AND u.is_active AND q.question_type = 'mcq' AND q.is_active
        ORDER BY random()
        LIMIT 10
        FOR SHARE OF u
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
        SELECT %s, %s, %s, %s, %s, 'in_progress', started_at, started_at + %s FROM timing
        RETURNING started_at
        """,
        (exam_id, learner.id, body.courseId, f"{course['title']} 모의시험", EXAM_RULES, EXAM_DURATION),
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


@router.post(
    "/{examSessionId}/submit",
    response_model=ExamResult,
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409)},
)
def submit_exam(
    exam_id: Annotated[str, Path(alias="examSessionId")],
    body: SubmitExam,
    learner: Learner,
    db: AuthDatabase,
    request: Request,
) -> ExamResult:
    expire_overdue_exams(db, learner.id)
    exam = require_owned_exam(db, learner, request, exam_id, for_submission=True)
    if exam["status"] == "submitted":
        raise ApiError(409, "ALREADY_SUBMITTED", "이미 제출한 시험입니다.")
    if exam["status"] == "expired":
        db.commit()  # 방금 닫았을 수 있다. 오류 응답은 트랜잭션을 되돌리므로 먼저 저장한다
        raise ApiError(409, "EXAM_EXPIRED", "시험 시간이 끝나 답안을 제출할 수 없습니다.")
    if exam["status"] != "in_progress":
        raise ApiError(409, "EXAM_NOT_ACTIVE", "진행 중인 시험만 제출할 수 있습니다.")

    save_exam_submission(db, exam_id, body.answers)
    # 시험 중이라 미룬 오탐 확정 신고의 답변 재생성을 같은 트랜잭션에서 등록한다(상태를 바꾼 뒤에 부른다)
    enqueue_reruns_after_exam(db, learner_id=learner.id, request_id=get_request_id(request))
    result = read_exam_result(db, exam_id, learner.id)
    db.commit()
    return result


@router.get(
    "/{examSessionId}/result",
    response_model=ExamResult,
    response_model_exclude_none=True,
    responses={404: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}},
)
def get_exam_result(
    exam_id: Annotated[str, Path(alias="examSessionId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
) -> ExamResult:
    expire_overdue_exams(db, learner.id)
    exam = require_owned_exam(db, learner, request, exam_id)
    if exam["status"] == "in_progress":
        raise ApiError(409, "EXAM_IN_PROGRESS", "시험을 제출한 뒤 결과를 볼 수 있습니다.")
    if exam["status"] not in ENDED_STATUSES:
        raise ApiError(409, "EXAM_NOT_ACTIVE", "끝난 시험의 결과만 조회할 수 있습니다.")
    return read_exam_result(db, exam_id, learner.id)
