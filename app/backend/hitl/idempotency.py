from collections.abc import Callable
from typing import TypeVar

from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


def idempotent_response(
    db: AuthDatabase,
    user_id: str,
    operation: str,
    key: str | None,
    request_hash: str,
    response_status: int,
    perform: Callable[[], ResponseModel],
) -> ResponseModel | JSONResponse:
    if not key or not key.strip() or len(key) > 255:
        raise ApiError(400, "INVALID_IDEMPOTENCY_KEY", "Idempotency-Key는 1~255자로 입력하세요.")

    scope = (user_id, operation, key)
    # Roll back the reservation before ApiRoute turns a business error into a response.
    with db.transaction():
        reserved = db.execute(
            """
            INSERT INTO idempotency_records (
                actor_user_id, operation, idempotency_key, request_hash, status, created_at
            )
            VALUES (%s, %s, %s, %s, 'processing', now())
            ON CONFLICT (actor_user_id, operation, idempotency_key) DO NOTHING
            RETURNING 1
            """,
            (*scope, request_hash),
        ).fetchone()
        if reserved is None:
            return replay_response(db, scope, request_hash)

        result = perform()
        db.execute(
            """
            UPDATE idempotency_records
            SET status = 'completed', response_status = %s, response_body = %s, completed_at = clock_timestamp()
            WHERE actor_user_id = %s AND operation = %s AND idempotency_key = %s
            """,
            (response_status, Jsonb(result.model_dump(mode="json", exclude_none=True)), *scope),
        )
    db.commit()
    return result


def replay_response(db: AuthDatabase, scope: tuple[str, str, str], request_hash: str) -> JSONResponse:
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
