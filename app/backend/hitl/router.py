from hashlib import sha256
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb

from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.hitl.appeals import create_appeal, read_appeals
from app.backend.hitl.schemas import Appeal, CreateAppeal
from app.backend.learning.router import Learner

router = APIRouter(
    tags=["hitl"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


async def request_body_hash(request: Request) -> str:
    return sha256(await request.body()).hexdigest()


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
    if not idempotency_key or not idempotency_key.strip() or len(idempotency_key) > 255:
        raise ApiError(400, "INVALID_IDEMPOTENCY_KEY", "Idempotency-Key는 1~255자로 입력하세요.")

    # Roll back the reservation before ApiRoute turns a business error into a response.
    with db.transaction():
        result = file_idempotent_appeal(db, learner.id, body, idempotency_key, request_hash, get_request_id(request))
    db.commit()
    return result


def file_idempotent_appeal(
    db: AuthDatabase, user_id: str, body: CreateAppeal, idempotency_key: str, request_hash: str, request_id: str,
) -> Appeal | JSONResponse:
    scope = (user_id, "POST /appeals", idempotency_key)
    reserved = db.execute(
        """
        INSERT INTO idempotency_records (actor_user_id, operation, idempotency_key, request_hash, status, created_at)
        VALUES (%s, %s, %s, %s, 'processing', now())
        ON CONFLICT (actor_user_id, operation, idempotency_key) DO NOTHING
        RETURNING 1
        """,
        (*scope, request_hash),
    ).fetchone()
    if reserved is None:
        saved = db.execute(
            """
            SELECT request_hash, status, response_body, response_status FROM idempotency_records
            WHERE actor_user_id = %s AND operation = %s AND idempotency_key = %s
            """,
            scope,
        ).fetchone()
        if saved["request_hash"] != request_hash:
            raise ApiError(422, "IDEMPOTENCY_KEY_REUSED", "같은 Idempotency-Key로 다른 내용의 요청을 보냈습니다.")
        if saved["status"] != "completed":
            raise ApiError(409, "IDEMPOTENCY_IN_PROGRESS", "요청을 처리 중입니다.")
        return JSONResponse(
            saved["response_body"], status_code=saved["response_status"], headers={"Idempotent-Replayed": "true"},
        )

    appeal = create_appeal(db, user_id, body, request_id)
    db.execute(
        """
        UPDATE idempotency_records
        SET status = 'completed', response_status = 200, response_body = %s, completed_at = clock_timestamp()
        WHERE actor_user_id = %s AND operation = %s AND idempotency_key = %s
        """,
        (Jsonb(appeal.model_dump(mode="json", exclude_none=True)), *scope),
    )
    return appeal
