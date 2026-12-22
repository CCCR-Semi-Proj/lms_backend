from secrets import token_hex

from app.backend.admin.schemas import AdminUser, CreateUser, UpdateUser
from app.backend.auth.accounts import AuthDatabase
from app.backend.auth.router import unauthorized
from app.backend.auth.security import password_hash
from app.backend.errors import ApiError


def read_admin_users(db: AuthDatabase, user_id: str | None = None) -> list[AdminUser]:
    rows = db.execute(
        """
        SELECT u.user_id AS id, u.name, u.email, u.role, u.active, u.last_login_at AS "lastLoginAt",
            ARRAY(SELECT m.course_id FROM course_memberships m WHERE m.user_id = u.user_id ORDER BY m.course_id)
                AS "courseIds"
        FROM users u
        WHERE (%s::text IS NULL OR u.user_id = %s)
        ORDER BY u.user_id
        """,
        (user_id, user_id),
    ).fetchall()
    return [AdminUser.model_validate(row) for row in rows]


def replace_user_courses(db: AuthDatabase, user_id: str, course_ids: list[str]) -> None:
    courses = db.execute(
        "SELECT course_id FROM courses WHERE course_id = ANY(%s::text[]) ORDER BY course_id FOR KEY SHARE",
        (course_ids,),
    ).fetchall()
    if len(courses) != len(course_ids):
        raise ApiError(400, "INVALID_COURSE", "존재하는 과목만 지정할 수 있습니다.")

    db.execute(
        "DELETE FROM course_memberships WHERE user_id = %s AND course_id <> ALL(%s::text[])",
        (user_id, course_ids),
    )
    db.execute(
        """
        INSERT INTO course_memberships (user_id, course_id)
        SELECT %s, course_id FROM unnest(%s::text[]) AS selected(course_id)
        ON CONFLICT (user_id, course_id) DO NOTHING
        """,
        (user_id, course_ids),
    )


def create_user(db: AuthDatabase, admin_id: str, body: CreateUser) -> AdminUser:
    actor = db.execute(
        "SELECT role, active FROM users WHERE user_id = %s FOR NO KEY UPDATE", (admin_id,),
    ).fetchone()
    if actor is None or not actor["active"]:
        raise unauthorized()
    if actor["role"] != "admin":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 작업은 관리자 역할만 할 수 있습니다.")
    user_id = f"usr-{token_hex(16)}"
    created = db.execute(
        """
        INSERT INTO users (user_id, email, name, role, password_hash)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (email) DO NOTHING RETURNING user_id
        """,
        (user_id, body.email, body.name, body.role, password_hash.hash(body.password)),
    ).fetchone()
    if created is None:
        raise ApiError(409, "EMAIL_ALREADY_EXISTS", "이미 사용 중인 이메일입니다.")
    replace_user_courses(db, user_id, sorted(set(body.courseIds)))
    return read_admin_users(db, user_id)[0]


def update_user(
    db: AuthDatabase, admin_id: str, user_id: str, body: UpdateUser,
) -> tuple[AdminUser, AdminUser]:
    # Lock both accounts in a consistent order before checking authority and taking the audit snapshot.
    accounts = {
        row["user_id"]: row
        for row in db.execute(
            """
            SELECT user_id, role, active FROM users
            WHERE user_id IN (%s, %s)
            ORDER BY user_id FOR NO KEY UPDATE
            """,
            (admin_id, user_id),
        ).fetchall()
    }
    actor = accounts.get(admin_id)
    if actor is None or not actor["active"]:
        raise unauthorized()
    if actor["role"] != "admin":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 작업은 관리자 역할만 할 수 있습니다.")
    if user_id not in accounts:
        raise ApiError(404, "NOT_FOUND", "사용자를 찾을 수 없습니다.")

    (before,) = read_admin_users(db, user_id)
    role = body.get("role", before.role)
    active = body.get("active", before.active)
    if admin_id == user_id and (role != "admin" or not active):
        raise ApiError(
            403, "SELF_ADMIN_LOCKOUT", "자신의 관리자 권한을 낮추거나 계정을 비활성화할 수 없습니다.",
        )

    course_ids = sorted(set(body.get("courseIds", before.courseIds)))
    if course_ids != before.courseIds:
        replace_user_courses(db, user_id, course_ids)
    if (role, active) != (before.role, before.active):
        db.execute("UPDATE users SET role = %s, active = %s WHERE user_id = %s", (role, active, user_id))
    return before, before.model_copy(update={"role": role, "active": active, "courseIds": course_ids})
