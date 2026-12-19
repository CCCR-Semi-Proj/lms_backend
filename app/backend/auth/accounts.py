from typing import Annotated, Literal

from fastapi import Depends
from psycopg import Connection, sql
from pydantic import BaseModel

from app.database import get_db

AUTH_SCHEMA = "lms_mvp"
UserRole = Literal["learner", "instructor", "admin"]


class User(BaseModel):
    id: str
    name: str
    email: str
    role: UserRole
    courseIds: list[str]


def use_auth_schema(db: Connection) -> None:
    db.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(AUTH_SCHEMA)))


def get_auth_db(db: Annotated[Connection, Depends(get_db)]) -> Connection:
    use_auth_schema(db)
    return db


AuthDatabase = Annotated[Connection, Depends(get_auth_db)]


def get_active_user(db: Connection, user_id: str) -> User | None:
    row = db.execute(
        """
        SELECT u.user_id AS id, u.name, u.email, u.role,
            CASE WHEN u.role = 'admin' THEN ARRAY[]::text[] ELSE ARRAY(
                SELECT course_id FROM course_memberships
                WHERE user_id = u.user_id ORDER BY course_id
            ) END AS "courseIds"
        FROM users u
        WHERE u.user_id = %s AND u.active
        """,
        (user_id,),
    ).fetchone()
    return User.model_validate(row) if row is not None else None
