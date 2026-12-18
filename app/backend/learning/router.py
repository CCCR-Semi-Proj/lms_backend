from secrets import token_hex
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, Path, Request

from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import get_current_user
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.learning.schemas import Course, UnitDetail, UnitSummary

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


def reject_unenrolled(
    db: AuthDatabase,
    learner: User,
    request: Request,
    target_type: str,
    target_id: str,
) -> NoReturn:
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
    # Start from enrollment to distinguish empty courses from denied access.
    rows = db.execute(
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
        LEFT JOIN units u ON u.course_id = m.course_id
        LEFT JOIN sections s ON s.unit_id = u.unit_id
        LEFT JOIN section_completions sc ON sc.section_id = s.section_id AND sc.user_id = m.user_id
        WHERE m.user_id = %s AND m.course_id = %s
        GROUP BY u.unit_id
        ORDER BY u.sort_order, u.unit_id
        """,
        (learner.id, course_id),
    ).fetchall()
    if not rows:
        reject_unenrolled(db, learner, request, "course", course_id)
    return [row for row in rows if row["id"] is not None]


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
                'body', s.body,
                'source', jsonb_build_object(
                    'docId', d.doc_id, 'docVersion', d.version, 'title', d.title
                )
            ) END AS section
        FROM units u
        LEFT JOIN course_memberships m ON m.course_id = u.course_id AND m.user_id = %s
        LEFT JOIN sections s ON s.unit_id = u.unit_id AND m.user_id IS NOT NULL
        LEFT JOIN section_completions sc ON sc.section_id = s.section_id AND sc.user_id = m.user_id
        LEFT JOIN document_versions d ON d.doc_id = s.doc_id AND d.version = s.doc_version
        WHERE u.unit_id = %s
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
