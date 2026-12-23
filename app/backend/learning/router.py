from secrets import token_hex
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, Path, Query, Request

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import get_current_user
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.learning.progress import build_progress
from app.backend.learning.schemas import Course, ProgressReport, UnitDetail, UnitSummary

router = APIRouter(
    tags=["learning"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


def require_learner(user: Annotated[User, Depends(get_current_user)]) -> User:
    if user.role != "learner":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 기능은 수강생만 사용할 수 있습니다.")
    return user


Learner = Annotated[User, Depends(require_learner)]


def audit_access_denied(
    db: AuthDatabase,
    learner: User,
    request: Request,
    target_type: str,
    target_id: str,
) -> None:
    db.execute(
        """
        INSERT INTO audit_logs (
            audit_id, actor_user_id, actor_name, actor_role, action,
            target_type, target_id, request_id, created_at
        )
        VALUES (%s, %s, %s, %s, 'access.denied', %s, %s, %s, now())
        """,
        (
            f"aud-{token_hex(16)}", learner.id, learner.name, learner.role,
            target_type, target_id, get_request_id(request),
        ),
    )
    # Keep the audit entry when the 403 unwinds the database dependency.
    db.commit()


def reject_unenrolled(
    db: AuthDatabase, learner: User, request: Request, target_type: str, target_id: str,
) -> NoReturn:
    audit_access_denied(db, learner, request, target_type, target_id)
    raise ApiError(403, "NOT_ENROLLED", "이 과목에 수강 등록되어 있지 않습니다.")


@router.get("/courses", response_model=list[Course])
def list_courses(learner: Learner, db: AuthDatabase):
    return db.execute(
        """
        SELECT c.course_id AS id, c.title
        FROM course_memberships m
        JOIN courses c ON c.course_id = m.course_id
        WHERE m.user_id = %s
        ORDER BY c.course_id
        """,
        (learner.id,),
    ).fetchall()


@router.get("/courses/{courseId}/units", response_model=list[UnitSummary])
def list_course_units(
    course_id: Annotated[str, Path(alias="courseId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
):
    rows = read_unit_summaries(db, learner.id, course_id)
    if not rows:
        reject_unenrolled(db, learner, request, "course", course_id)
    return [row for row in rows if row["id"] is not None]


def read_unit_summaries(db: AuthDatabase, user_id: str, course_id: str, unit_id: str | None = None):
    # Start from enrollment to distinguish empty courses from denied access.
    return db.execute(
        """
        SELECT u.unit_id AS id, u.course_id AS "courseId", u.sort_order AS "sortOrder",
            u.title, u.summary, count(s.section_id) AS "sectionCount",
            coalesce(
                array_agg(s.section_id ORDER BY s.sort_order, s.section_id)
                    FILTER (WHERE sc.section_id IS NOT NULL),
                ARRAY[]::text[]
            ) AS "completedSectionIds",
            count(s.section_id) > 0 AND count(sc.section_id) = count(s.section_id) AS completed
        FROM course_memberships m
        LEFT JOIN units u ON u.course_id = m.course_id AND u.is_active
            AND (%s::text IS NULL OR u.unit_id = %s)
        LEFT JOIN sections s ON s.unit_id = u.unit_id
        LEFT JOIN section_completions sc ON sc.section_id = s.section_id AND sc.user_id = m.user_id
        WHERE m.user_id = %s AND m.course_id = %s
        GROUP BY u.unit_id
        ORDER BY u.sort_order, u.unit_id
        """,
        (unit_id, unit_id, user_id, course_id),
    ).fetchall()


@router.get("/units/{unitId}", response_model=UnitDetail, responses={404: {"model": ApiErrorBody}})
def get_unit(
    unit_id: Annotated[str, Path(alias="unitId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
) -> UnitDetail:
    rows = db.execute(
        """
        SELECT u.unit_id AS id, u.course_id AS "courseId", u.sort_order AS "sortOrder",
            u.title, u.summary, m.user_id IS NOT NULL AS enrolled,
            sc.section_id AS completed_section_id,
            CASE WHEN s.section_id IS NOT NULL THEN jsonb_build_object(
                'id', s.section_id,
                'sortOrder', s.sort_order,
                'kind', s.kind,
                'title', s.title,
                'body', s.body
            ) END AS section
        FROM units u
        LEFT JOIN course_memberships m ON m.course_id = u.course_id AND m.user_id = %s
        LEFT JOIN sections s ON s.unit_id = u.unit_id AND m.user_id IS NOT NULL
        LEFT JOIN section_completions sc ON sc.section_id = s.section_id AND sc.user_id = m.user_id
        WHERE u.unit_id = %s AND u.is_active
        ORDER BY s.sort_order, s.section_id
        """,
        (learner.id, unit_id),
    ).fetchall()
    if not rows:
        raise ApiError(404, "NOT_FOUND", "단원을 찾을 수 없습니다.")
    unit = rows[0]
    if not unit["enrolled"]:
        reject_unenrolled(db, learner, request, "unit", unit_id)

    sections = [row["section"] for row in rows if row["section"] is not None]
    completed_section_ids = [
        row["completed_section_id"] for row in rows if row["completed_section_id"] is not None
    ]
    return UnitDetail.model_validate({
        **unit,
        "sections": sections,
        "sectionCount": len(sections),
        "completedSectionIds": completed_section_ids,
        "completed": bool(sections) and len(sections) == len(completed_section_ids),
    })


@router.post(
    "/units/{unitId}/sections/{sectionId}/complete",
    response_model=UnitSummary,
    responses={404: {"model": ApiErrorBody}},
)
def complete_section(
    unit_id: Annotated[str, Path(alias="unitId")],
    section_id: Annotated[str, Path(alias="sectionId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
) -> UnitSummary:
    unit = db.execute("SELECT course_id FROM units WHERE unit_id = %s AND is_active FOR SHARE", (unit_id,)).fetchone()
    if unit is None:
        raise ApiError(404, "NOT_FOUND", "단원을 찾을 수 없습니다.")

    course_id = unit["course_id"]
    membership = db.execute(
        "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
        (learner.id, course_id),
    ).fetchone()
    if membership is None:
        reject_unenrolled(db, learner, request, "unit", unit_id)

    section = db.execute(
        "SELECT 1 FROM sections WHERE section_id = %s AND unit_id = %s FOR SHARE",
        (section_id, unit_id),
    ).fetchone()
    if section is None:
        raise ApiError(404, "NOT_FOUND", "이 단원에서 섹션을 찾을 수 없습니다.")

    db.execute(
        """
        INSERT INTO section_completions (user_id, section_id, completed_at)
        VALUES (%s, %s, now())
        ON CONFLICT (user_id, section_id) DO NOTHING
        """,
        (learner.id, section_id),
    )
    (summary,) = read_unit_summaries(db, learner.id, course_id, unit_id)
    result = UnitSummary.model_validate(summary)
    db.commit()
    return result


@router.get("/learners/{userId}/progress", response_model=ProgressReport)
def get_progress(
    user_id: Annotated[str, Path(alias="userId")],
    learner: Learner,
    db: AuthDatabase,
    request: Request,
    course_id: Annotated[str | None, Query(alias="courseId")] = None,
) -> ProgressReport:
    if user_id not in ("me", learner.id):
        audit_access_denied(db, learner, request, "progress", user_id)
        raise ApiError(403, "FORBIDDEN_OWNER", "본인의 진도만 조회할 수 있습니다.")

    if course_id is None:
        if not learner.courseIds:
            reject_unenrolled(db, learner, request, "progress", learner.id)
        course_id = learner.courseIds[0]

    rows = read_unit_summaries(db, learner.id, course_id)
    if not rows:
        reject_unenrolled(db, learner, request, "course", course_id)
    summaries = [UnitSummary.model_validate(row) for row in rows if row["id"] is not None]
    return build_progress(db, learner.id, course_id, summaries)
