from hashlib import sha256
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Path, Query, Request
from fastapi.responses import JSONResponse

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import get_current_user
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.hitl.appeals import appeal_course, create_appeal, decide_appeal, read_appeals
from app.backend.hitl.idempotency import idempotent_response
from app.backend.hitl.schemas import Appeal, AppealDecisionAccepted, CreateAppeal, DecideAppeal
from app.backend.learning.router import Learner, audit_access_denied

router = APIRouter(
    tags=["hitl"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


async def request_body_hash(request: Request) -> str:
    return sha256(await request.body()).hexdigest()


def require_instructor(user: Annotated[User, Depends(get_current_user)]) -> User:
    if user.role != "instructor":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 기능은 강사만 사용할 수 있습니다.")
    return user


Instructor = Annotated[User, Depends(require_instructor)]


@router.get("/appeals", response_model=list[Appeal], response_model_exclude_none=True)
def list_appeals(learner: Learner, db: AuthDatabase) -> list[Appeal]:
    return read_appeals(db, learner.id)


@router.post(
    "/appeals",
    response_model=Appeal,
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409)},
)
def file_appeal(
    body: CreateAppeal,
    learner: Learner,
    db: AuthDatabase,
    request: Request,
    request_hash: Annotated[str, Depends(request_body_hash)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> Appeal | JSONResponse:
    return idempotent_response(
        db, learner.id, "POST /appeals", idempotency_key, request_hash, 200,
        lambda: create_appeal(db, learner.id, body, get_request_id(request)),
    )


@router.get("/hitl/appeals", response_model=list[Appeal], response_model_exclude_none=True)
def instructor_appeals(
    instructor: Instructor,
    db: AuthDatabase,
    status: Annotated[Literal["pending", "done"], Query()] = "pending",
) -> list[Appeal]:
    return read_appeals(db, instructor.id, instructor=True, decided=status == "done")


@router.post(
    "/hitl/appeals/{id}/decision",
    status_code=202,
    response_model=AppealDecisionAccepted,
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409)},
)
def file_appeal_decision(
    appeal_id: Annotated[str, Path(alias="id")],
    body: DecideAppeal,
    instructor: Instructor,
    db: AuthDatabase,
    request: Request,
    request_hash: Annotated[str, Depends(request_body_hash)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> AppealDecisionAccepted | JSONResponse:
    course_id = appeal_course(db, appeal_id)
    membership = db.execute(
        """
        SELECT 1 FROM course_memberships
        WHERE user_id = %s AND course_id = %s
        FOR KEY SHARE
        """,
        (instructor.id, course_id),
    ).fetchone()
    if membership is None:
        audit_access_denied(db, instructor, request, "appeal", appeal_id)
        raise ApiError(403, "NOT_ASSIGNED_COURSE", "담당 과목의 이의신청만 결정할 수 있습니다.")

    return idempotent_response(
        db, instructor.id, f"POST /hitl/appeals/{appeal_id}/decision", idempotency_key, request_hash, 202,
        lambda: decide_appeal(db, instructor.id, appeal_id, body, get_request_id(request)),
    )
