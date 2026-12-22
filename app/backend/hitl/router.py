from hashlib import sha256
from json import loads
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Path, Query, Request
from fastapi.responses import JSONResponse

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import get_current_user
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.hitl.appeals import appeal_course, create_appeal, decide_appeal, read_appeals
from app.backend.hitl.block_reports import (
    BlockReport,
    CreateBlockReport,
    DecideBlockReport,
    ReportDecisionAccepted,
    create_block_report,
    decide_block_report,
    read_block_reports,
    report_course,
)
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


def log_approval_context(
    request: Request,
    result: Appeal | BlockReport | AppealDecisionAccepted | ReportDecisionAccepted | JSONResponse,
) -> None:
    data = loads(result.body) if isinstance(result, JSONResponse) else result.model_dump()
    item = data.get("item", data)
    request.state.approval_id = item["id"]
    request.state.thread_id = item["threadId"]
    request.state.exam_session_id = item.get("context", {}).get("examSessionId")


def require_instructor(user: Annotated[User, Depends(get_current_user)]) -> User:
    if user.role != "instructor":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 기능은 강사만 사용할 수 있습니다.")
    return user


Instructor = Annotated[User, Depends(require_instructor)]


def lock_course_assignment(
    db: AuthDatabase, instructor: User, request: Request, course_id: str,
    target_type: str, target_id: str, denied_message: str,
) -> None:
    membership = db.execute(
        """
        SELECT 1 FROM course_memberships
        WHERE user_id = %s AND course_id = %s
        FOR KEY SHARE
        """,
        (instructor.id, course_id),
    ).fetchone()
    if membership is None:
        audit_access_denied(db, instructor, request, target_type, target_id)
        raise ApiError(403, "NOT_ASSIGNED_COURSE", denied_message)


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
    result = idempotent_response(
        db, learner.id, "POST /appeals", idempotency_key, request_hash, 200,
        lambda: create_appeal(db, learner.id, body, get_request_id(request)),
    )
    log_approval_context(request, result)
    return result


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
    lock_course_assignment(
        db, instructor, request, appeal_course(db, appeal_id), "appeal", appeal_id,
        "담당 과목의 이의신청만 결정할 수 있습니다.",
    )
    request.state.approval_id = appeal_id
    result = idempotent_response(
        db, instructor.id, f"POST /hitl/appeals/{appeal_id}/decision", idempotency_key, request_hash, 202,
        lambda: decide_appeal(db, instructor.id, appeal_id, body, get_request_id(request)),
    )
    log_approval_context(request, result)
    return result


@router.get("/block-reports", response_model=list[BlockReport], response_model_exclude_none=True)
def list_block_reports(learner: Learner, db: AuthDatabase) -> list[BlockReport]:
    return read_block_reports(db, learner.id)


@router.post(
    "/block-reports", response_model=BlockReport, response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409, 422)},
)
def file_block_report(
    body: CreateBlockReport, learner: Learner, db: AuthDatabase, request: Request,
    request_hash: Annotated[str, Depends(request_body_hash)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> BlockReport | JSONResponse:
    result = idempotent_response(
        db, learner.id, "POST /block-reports", idempotency_key, request_hash, 200,
        lambda: create_block_report(db, learner, body, get_request_id(request)),
    )
    log_approval_context(request, result)
    return result


@router.get("/hitl/block-reports", response_model=list[BlockReport], response_model_exclude_none=True)
def instructor_block_reports(
    instructor: Instructor, db: AuthDatabase,
    status: Annotated[Literal["pending", "done"], Query()] = "pending",
) -> list[BlockReport]:
    return read_block_reports(db, instructor.id, instructor=True, decided=status == "done")


@router.post(
    "/hitl/block-reports/{id}/decision", status_code=202,
    response_model=ReportDecisionAccepted, response_model_exclude_none=True,
    responses={status: {"model": ApiErrorBody} for status in (400, 404, 409, 422)},
)
def file_block_report_decision(
    report_id: Annotated[str, Path(alias="id", pattern=r"^[^\x00]+$", max_length=200)],
    body: DecideBlockReport, instructor: Instructor, db: AuthDatabase, request: Request,
    request_hash: Annotated[str, Depends(request_body_hash)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ReportDecisionAccepted | JSONResponse:
    lock_course_assignment(
        db, instructor, request, report_course(db, report_id), "block_report", report_id,
        "담당 과목의 차단 신고만 결정할 수 있습니다.",
    )
    request.state.approval_id = report_id
    result = idempotent_response(
        db, instructor.id, f"POST /hitl/block-reports/{report_id}/decision", idempotency_key, request_hash, 202,
        lambda: decide_block_report(db, instructor, report_id, body, get_request_id(request)),
    )
    log_approval_context(request, result)
    return result
