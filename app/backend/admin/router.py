import logging
from hashlib import sha256
from secrets import token_hex
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app.backend.admin.audit import read_audit_logs
from app.backend.admin.content_storage import ContentStorageError
from app.backend.admin.contents import read_contents, register_document, reprocess_document
from app.backend.admin.harness_monitoring import read_review_queue, read_security_incidents
from app.backend.admin.harness_rules import read_harness_rule_versions, read_harness_rules, update_harness_rule
from app.backend.admin.model_settings import read_latest_config, read_model_settings, save_model_settings
from app.backend.admin.operations import EvalDashboard, TraceDetail, TraceSummary, read_eval_dashboard, read_trace, read_traces
from app.backend.admin.permissions import read_role_permissions
from app.backend.admin.schemas import (
    AdminSection,
    AdminQuestion,
    AdminQuestionDetail,
    AdminUnit,
    AdminUser,
    AuditLog,
    ContentDocument,
    CreateUser,
    CreateUnit,
    HarnessRule,
    HarnessRuleVersion,
    ImportResult,
    ImportSections,
    QuestionInput,
    ModelSettings,
    RegisterContent,
    RolePermission,
    RuleReviewItem,
    SecurityIncident,
    UpdateHarnessRule,
    UpdateModelSettings,
    UpdateUnit,
    UpdateUser,
)
from app.backend.admin.system_status import SystemStatus, read_system_status
from app.backend.admin.users import create_user, read_admin_users, update_user
from app.backend.auth.accounts import AuthDatabase, User
from app.backend.auth.router import get_current_user
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.learning.schemas import Course
from app.safety.vision.board import read_vision_board
from app.safety.vision.schemas import VisionBoard


class ContentRoute(ApiRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        # Convert body validation failures to the content API's error format.
        async def handle(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                if self.path.endswith("/questions:import"):
                    error = ApiError(400, "INVALID_QUESTION", "문제 형식과 필수 항목을 확인하세요.")
                elif self.path.endswith("/sections:import"):
                    error = ApiError(400, "INVALID_SECTION", "섹션의 키, 제목, 종류 및 본문을 확인하세요.")
                elif self.path.endswith("/users/{user_id}") or (self.path.endswith("/users") and request.method == "POST"):
                    error = ApiError(400, "INVALID_USER", "계정 역할, 활성 상태 및 과목 목록을 확인하세요.")
                elif self.path.endswith("/models/settings"):
                    error = ApiError(400, "INVALID_MODEL_SETTINGS", "기능별 모델과 일일 토큰 상한을 확인하세요.")
                elif self.path.endswith("/harness/rules/{rule_id}"):
                    error = ApiError(400, "INVALID_HARNESS_RULE", "규칙에서 허용하는 설정과 기준값을 확인하세요.")
                elif self.path.endswith("/contents"):
                    error = ApiError(400, "INVALID_CONTENT", "문서 이름, 제목, 단원 또는 본문을 확인하세요.")
                elif request.method == "PATCH":
                    error = ApiError(400, "INVALID_UNIT", "단원 제목과 요약을 확인하세요.")
                elif any(item["loc"] == ("body", "courseId") for item in exc.errors()):
                    error = ApiError(400, "INVALID_COURSE", "과목을 선택하세요.")
                else:
                    error = ApiError(400, "INVALID_UNIT", "단원 제목과 표시 순서를 확인하세요.")
                return JSONResponse(
                    {**error.detail, "request_id": get_request_id(request)}, status_code=error.status_code,
                )

        return handle


router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    route_class=ContentRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)


def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    if user.role != "admin":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 작업은 관리자 역할만 할 수 있습니다.")
    return user


Admin = Annotated[User, Depends(require_admin)]


def audit_change(
    db: AuthDatabase, admin: User, request: Request, action: str, target_id: str, before: dict | None, after: dict,
    *, target_type: str = "unit",
) -> None:
    db.execute(
        """
        INSERT INTO audit_logs (
            audit_id, actor_user_id, actor_name, actor_role, action,
            target_type, target_id, before_data, after_data, request_id, created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
        """,
        (
            f"aud-{token_hex(16)}", admin.id, admin.name, admin.role, action, target_type, target_id,
            Jsonb(before) if before is not None else None, Jsonb(after), get_request_id(request),
        ),
    )


@router.get("/users", response_model=list[AdminUser], response_model_exclude_none=True)
def list_users(admin: Admin, db: AuthDatabase) -> list[AdminUser]:
    return read_admin_users(db)


@router.get("/courses", response_model=list[Course])
def list_admin_courses(admin: Admin, db: AuthDatabase):
    return db.execute("SELECT course_id AS id, title FROM courses ORDER BY title, course_id").fetchall()


@router.post("/users", status_code=201, response_model=AdminUser, response_model_exclude_none=True,
             responses={400: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}})
def post_user(body: CreateUser, admin: Admin, db: AuthDatabase, request: Request) -> AdminUser:
    with db.transaction():
        created = create_user(db, admin.id, body)
        audit_change(
            db, admin, request, "user.create", created.id, None,
            created.model_dump(include={"role", "active", "courseIds"}), target_type="user",
        )
    db.commit()
    return created


@router.get("/permissions", response_model=list[RolePermission])
def list_permissions(admin: Admin, request: Request) -> list[RolePermission]:
    return read_role_permissions(request.app.openapi()["paths"])


@router.get("/contents", response_model=list[ContentDocument], response_model_exclude_none=True)
def list_contents(admin: Admin, db: AuthDatabase) -> list[ContentDocument]:
    return read_contents(db)


async def parse_content_upload(request: Request, admin: Admin) -> tuple[RegisterContent, bytes | None]:
    try:
        if request.headers.get("content-type", "").split(";")[0].strip().lower() == "multipart/form-data":
            async with request.form() as form:
                upload = form.get("file")
                if not isinstance(upload, UploadFile) or not upload.filename:
                    raise ApiError(400, "INVALID_CONTENT", "업로드할 파일을 선택하세요.")
                name = upload.filename
                extension = name.lower().rsplit(".", 1)[-1] if "." in name else ""
                if extension not in {"pdf", "md", "markdown"}:
                    raise ApiError(400, "INVALID_CONTENT", "PDF 또는 Markdown 파일만 업로드할 수 있습니다.")
                data = await upload.read(10 * 1024 * 1024 + 1)
                if not data or len(data) > 10 * 1024 * 1024:
                    raise ApiError(400, "INVALID_CONTENT", "파일이 비어 있거나 10MB를 초과합니다.")
                if extension == "pdf":
                    if not data.startswith(b"%PDF-"):
                        raise ApiError(400, "INVALID_CONTENT", "올바른 PDF 파일이 아닙니다.")
                    text, pdf = "", data
                else:
                    text, pdf = data.decode("utf-8"), None
                body = RegisterContent(fileName=name, unitId=form.get("unitId"), title=form.get("title"), body=text)
                return body, pdf
        return RegisterContent.model_validate(await request.json()), None
    except (ValidationError, UnicodeDecodeError, ValueError, TypeError):
        raise ApiError(400, "INVALID_CONTENT", "문서 이름, 제목, 단원 또는 본문을 확인하세요.") from None


@router.post(
    "/contents", response_model=ContentDocument, response_model_exclude_none=True,
    responses={400: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}, 503: {"model": ApiErrorBody}},
    openapi_extra={"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": {"type": "object", "required": ["file", "unitId"], "properties": {
            "file": {"type": "string", "format": "binary"}, "unitId": {"type": "string"},
            "title": {"type": "string"},
        }}},
        "application/json": {"schema": RegisterContent.model_json_schema()},
    }}},
)
def upload_content(upload: Annotated[tuple[RegisterContent, bytes | None], Depends(parse_content_upload)],
                   admin: Admin, db: AuthDatabase, request: Request) -> ContentDocument:
    body, pdf = upload
    fields = {"version", "status", "attempts", "s3Key"}
    try:
        with register_document(db, body, pdf) as document:
            audit_change(
                db, admin, request, "content.upload", f"{document.docId} v{document.version}",
                None, document.model_dump(include=fields), target_type="document_version",
            )
    except ContentStorageError as exc:
        logging.getLogger(__name__).warning("Content upload unavailable: %s", exc)
        raise ApiError(503, "CONTENT_STORAGE_UNAVAILABLE", "현재 자료 원본을 저장할 수 없습니다.") from None
    db.commit()
    return document


@router.post(
    "/contents/{doc_id}/reprocess", response_model=ContentDocument, response_model_exclude_none=True,
    responses={404: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}},
)
def reprocess_content(doc_id: str, admin: Admin, db: AuthDatabase, request: Request) -> ContentDocument:
    before, after = reprocess_document(db, doc_id)
    fields = {"version", "status", "attempts"}
    audit_change(
        db, admin, request, "content.reprocess", f"{after.docId} v{after.version}",
        before.model_dump(include=fields), after.model_dump(include=fields), target_type="document_version",
    )
    db.commit()
    return after


@router.get("/audit-logs", response_model=list[AuditLog], response_model_exclude_none=True)
def list_audit_logs(admin: Admin, db: AuthDatabase) -> list[AuditLog]:
    return read_audit_logs(db)


@router.get("/harness/rules", response_model=list[HarnessRule], response_model_exclude_none=True)
def list_harness_rules(admin: Admin, db: AuthDatabase) -> list[HarnessRule]:
    return read_harness_rules(db)


@router.patch(
    "/harness/rules/{rule_id}", response_model=HarnessRule, response_model_exclude_none=True,
    responses={code: {"model": ApiErrorBody} for code in (400, 404, 409)},
)
def patch_harness_rule(
    rule_id: str, body: UpdateHarnessRule, admin: Admin, db: AuthDatabase, request: Request,
) -> HarnessRule:
    before, after = update_harness_rule(db, rule_id, admin.id, body)
    fields = {"version", "enabled", "threshold"}
    audit_change(
        db, admin, request, "harness.rule.update", rule_id,
        before.model_dump(mode="json", include=fields, exclude_none=True),
        after.model_dump(mode="json", include=fields, exclude_none=True),
        target_type="harness_rule",
    )
    db.commit()
    return after


@router.get(
    "/harness/rules/{rule_id}/versions",
    response_model=list[HarnessRuleVersion],
    response_model_exclude_none=True,
    responses={404: {"model": ApiErrorBody}},
)
def list_harness_rule_versions(rule_id: str, admin: Admin, db: AuthDatabase) -> list[HarnessRuleVersion]:
    return read_harness_rule_versions(db, rule_id)


@router.get("/harness/review-queue", response_model=list[RuleReviewItem])
def list_harness_review_queue(admin: Admin, db: AuthDatabase) -> list[RuleReviewItem]:
    return read_review_queue(db)


@router.get("/harness/incidents", response_model=list[SecurityIncident], response_model_exclude_none=True)
def list_security_incidents(admin: Admin, db: AuthDatabase) -> list[SecurityIncident]:
    return read_security_incidents(db)


@router.get("/evals/dashboard", response_model=EvalDashboard, responses={503: {"model": ApiErrorBody}})
def get_eval_dashboard(admin: Admin, db: AuthDatabase) -> EvalDashboard:
    return read_eval_dashboard(db)


@router.get("/traces", response_model=list[TraceSummary])
def list_traces(admin: Admin, db: AuthDatabase, limit: Annotated[int, Query(ge=1, le=100)] = 50) -> list[TraceSummary]:
    return read_traces(db, limit)


@router.get("/traces/{request_id}", response_model=TraceDetail, responses={404: {"model": ApiErrorBody}})
def get_trace(
    request_id: Annotated[str, Path(pattern=r"^[^\x00]+$", max_length=255)], admin: Admin, db: AuthDatabase,
    trace_id: Annotated[str | None, Query(pattern=r"^[^\x00]+$", max_length=255)] = None,
) -> TraceDetail:
    return read_trace(db, request_id, trace_id)


@router.get("/system/status", response_model=SystemStatus, responses={503: {"model": ApiErrorBody}})
def get_system_status(admin: Admin, db: AuthDatabase) -> SystemStatus:
    return read_system_status(db)


@router.get("/vision/board", response_model=VisionBoard, response_model_exclude_unset=True)
def get_vision_board(admin: Admin, db: AuthDatabase) -> VisionBoard:
    return read_vision_board(db)


@router.get("/models/settings", response_model=ModelSettings)
def get_model_settings(admin: Admin, db: AuthDatabase) -> ModelSettings:
    return read_model_settings(db, read_latest_config(db))


@router.put("/models/settings", response_model=ModelSettings, responses={400: {"model": ApiErrorBody}})
def put_model_settings(
    body: UpdateModelSettings, admin: Admin, db: AuthDatabase, request: Request,
) -> ModelSettings:
    before, after = save_model_settings(db, body)
    result = read_model_settings(db, after)
    audit_change(
        db, admin, request, "model.settings.update", "model_settings",
        before.model_dump(mode="json"), after.model_dump(mode="json"), target_type="model_settings",
    )
    db.commit()
    return result


@router.patch(
    "/users/{user_id}",
    response_model=AdminUser,
    response_model_exclude_none=True,
    responses={400: {"model": ApiErrorBody}, 404: {"model": ApiErrorBody}},
)
def patch_user(user_id: str, body: UpdateUser, admin: Admin, db: AuthDatabase, request: Request) -> AdminUser:
    before, after = update_user(db, admin.id, user_id, body)
    if after != before:
        audited_fields = {"role", "active", "courseIds"}
        audit_change(
            db, admin, request, "user.update", user_id,
            before.model_dump(include=audited_fields), after.model_dump(include=audited_fields), target_type="user",
        )
    db.commit()
    return after


def read_admin_units(db: AuthDatabase, unit_id: str | None = None):
    return db.execute(
        """
        SELECT u.unit_id AS id, u.course_id AS "courseId", u.sort_order AS "sortOrder",
            u.title, coalesce(u.summary, '') AS summary, u.is_active AS "isActive",
            (SELECT count(*) FROM sections WHERE unit_id = u.unit_id) AS "sectionCount",
            (SELECT count(*) FROM documents WHERE unit_id = u.unit_id) AS "docCount",
            (SELECT count(*) FROM questions WHERE unit_id = u.unit_id AND is_active) AS "questionCount"
        FROM units u
        WHERE (%s::text IS NULL OR u.unit_id = %s)
        ORDER BY u.course_id, u.sort_order, u.unit_id
        """,
        (unit_id, unit_id),
    ).fetchall()


@router.get("/units", response_model=list[AdminUnit])
def list_units(admin: Admin, db: AuthDatabase):
    return read_admin_units(db)


@router.post("/units", response_model=AdminUnit, responses={400: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}})
def create_unit(body: CreateUnit, admin: Admin, db: AuthDatabase, request: Request):
    # Serialize order checks for simultaneous creates in the same course.
    course = db.execute(
        "SELECT course_id FROM courses WHERE course_id = %s FOR NO KEY UPDATE", (body.courseId,),
    ).fetchone()
    if course is None:
        raise ApiError(400, "INVALID_COURSE", "과목을 선택하세요.")
    if db.execute(
        "SELECT 1 FROM units WHERE course_id = %s AND sort_order = %s", (body.courseId, body.sortOrder),
    ).fetchone():
        raise ApiError(409, "DUPLICATE_ORDER", "같은 표시 순서의 단원이 이미 있습니다.")

    unit_id = f"unit-{token_hex(16)}"
    summary = body.summary or ""
    db.execute(
        "INSERT INTO units (unit_id, course_id, sort_order, title, summary) VALUES (%s, %s, %s, %s, %s)",
        (unit_id, body.courseId, body.sortOrder, body.title, summary),
    )
    unit = AdminUnit(
        id=unit_id, courseId=body.courseId, sortOrder=body.sortOrder,
        title=body.title, summary=summary, sectionCount=0, docCount=0, questionCount=0, isActive=True,
    )
    audit_change(db, admin, request, "unit.create", unit_id, None, unit.model_dump())
    return unit


@router.patch(
    "/units/{unit_id}",
    response_model=AdminUnit,
    responses={400: {"model": ApiErrorBody}, 404: {"model": ApiErrorBody}},
)
def update_unit(unit_id: str, body: UpdateUnit, admin: Admin, db: AuthDatabase, request: Request) -> AdminUnit:
    # Serialize patches so each edit and its audit entry use the latest values.
    before = db.execute(
        "SELECT title, summary FROM units WHERE unit_id = %s FOR NO KEY UPDATE",
        (unit_id,),
    ).fetchone()
    if before is None:
        raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")

    after = {**before, **body}
    if after != before:
        db.execute(
            "UPDATE units SET title = %s, summary = %s WHERE unit_id = %s",
            (after["title"], after["summary"], unit_id),
        )
        audit_change(db, admin, request, "unit.update", unit_id, before, after)

    (row,) = read_admin_units(db, unit_id)
    result = AdminUnit.model_validate(row)
    db.commit()
    return result


@router.delete("/units/{unit_id}", status_code=204)
def deactivate_unit(unit_id: str, admin: Admin, db: AuthDatabase, request: Request):
    with db.transaction():
        unit = db.execute("SELECT is_active FROM units WHERE unit_id = %s FOR UPDATE", (unit_id,)).fetchone()
        if unit is None:
            raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")
        if unit["is_active"]:
            db.execute("UPDATE units SET is_active = false WHERE unit_id = %s", (unit_id,))
            audit_change(db, admin, request, "unit.deactivate", unit_id,
                         {"isActive": True}, {"isActive": False})
    db.commit()


def read_sections(db: AuthDatabase, unit_id: str):
    return db.execute(
        """
        SELECT section_id AS id, key, sort_order AS "sortOrder", title, kind, body
        FROM sections WHERE unit_id = %s
        ORDER BY sort_order, section_id
        """,
        (unit_id,),
    ).fetchall()


@router.get("/units/{unit_id}/sections", response_model=list[AdminSection], responses={404: {"model": ApiErrorBody}})
def list_sections(unit_id: str, admin: Admin, db: AuthDatabase):
    if db.execute("SELECT 1 FROM units WHERE unit_id = %s", (unit_id,)).fetchone() is None:
        raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")
    return read_sections(db, unit_id)


def section_snapshot(section: dict) -> dict:
    details = {key: value for key, value in section.items() if key != "body"}
    details["bodySha256"] = sha256(section["body"].encode("utf-8")).hexdigest()
    return details


@router.post(
    "/units/{unit_id}/sections:import",
    response_model=ImportResult,
    responses={400: {"model": ApiErrorBody}, 404: {"model": ApiErrorBody}},
)
def import_sections(unit_id: str, body: ImportSections, admin: Admin, db: AuthDatabase, request: Request):
    incoming_keys = {section.key for section in body.sections}
    if len(incoming_keys) != len(body.sections):
        raise ApiError(400, "DUPLICATE_KEY", "섹션 키가 중복되었습니다.")

    # Keep the existing order and completion records consistent across concurrent imports.
    if db.execute("SELECT 1 FROM units WHERE unit_id = %s FOR NO KEY UPDATE", (unit_id,)).fetchone() is None:
        raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")

    existing = {section["key"]: section for section in read_sections(db, unit_id)}
    created = 0
    before = []
    after = []
    for sort_order, item in enumerate(body.sections, start=1):
        previous = existing.get(item.key)
        if previous is None:
            section_id = f"sec-{token_hex(16)}"
            created += 1
        else:
            section_id = previous["id"]
            before.append(section_snapshot(previous))

        db.execute(
            """
            INSERT INTO sections (section_id, unit_id, key, sort_order, title, kind, body)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (unit_id, key) DO UPDATE SET
                sort_order = EXCLUDED.sort_order, title = EXCLUDED.title,
                kind = EXCLUDED.kind, body = EXCLUDED.body
            """,
            (section_id, unit_id, item.key, sort_order, item.title, item.kind, item.body),
        )
        after.append(section_snapshot({**item.model_dump(), "id": section_id, "sortOrder": sort_order}))

    remaining = (section for key, section in existing.items() if key not in incoming_keys)
    for sort_order, section in enumerate(remaining, start=len(body.sections) + 1):
        if section["sortOrder"] == sort_order:
            continue
        db.execute("UPDATE sections SET sort_order = %s WHERE section_id = %s", (sort_order, section["id"]))
        before.append(section_snapshot(section))
        after.append(section_snapshot({**section, "sortOrder": sort_order}))

    result = ImportResult(created=created, updated=len(body.sections) - created)
    audit_change(
        db, admin, request, "section.import", unit_id,
        {"sections": before}, {"sections": after, **result.model_dump()},
    )
    return result


@router.get("/units/{unit_id}/questions", response_model=list[AdminQuestion])
def list_questions(unit_id: str, admin: Admin, db: AuthDatabase):
    if db.execute("SELECT 1 FROM units WHERE unit_id = %s", (unit_id,)).fetchone() is None:
        raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")
    return db.execute(
        '''SELECT question_id AS id, question_type AS "questionType", prompt, difficulty,
                  is_active AS "isActive", max_score AS "maxScore"
           FROM questions WHERE unit_id = %s ORDER BY is_active DESC, question_id''',
        (unit_id,),
    ).fetchall()


@router.get("/units/{unit_id}/questions/{question_id}", response_model=AdminQuestionDetail)
def get_question(unit_id: str, question_id: str, admin: Admin, db: AuthDatabase):
    question = db.execute(
        '''SELECT question_id AS id, question_type AS "questionType", prompt, difficulty,
                  is_active AS "isActive", max_score AS "maxScore", choices,
                  correct_choice AS "correctChoice", explanation, rubric
           FROM questions WHERE unit_id = %s AND question_id = %s''',
        (unit_id, question_id),
    ).fetchone()
    if question is None:
        raise ApiError(404, "NOT_FOUND", "문제를 찾을 수 없습니다.")
    return question


@router.delete("/units/{unit_id}/questions/{question_id}", status_code=204)
def deactivate_question(unit_id: str, question_id: str, admin: Admin, db: AuthDatabase, request: Request):
    with db.transaction():
        question = db.execute(
            "SELECT is_active FROM questions WHERE unit_id = %s AND question_id = %s FOR UPDATE",
            (unit_id, question_id),
        ).fetchone()
        if question is None:
            raise ApiError(404, "NOT_FOUND", "문제를 찾을 수 없습니다.")
        if question["is_active"]:
            db.execute("UPDATE questions SET is_active = false WHERE question_id = %s", (question_id,))
            audit_change(db, admin, request, "question.deactivate", question_id,
                         {"isActive": True}, {"isActive": False, "unitId": unit_id}, target_type="question")
    db.commit()


@router.post("/units/{unit_id}/questions:import", response_model=ImportResult)
def import_questions(unit_id: str, body: Annotated[list[QuestionInput], Body(min_length=1)], admin: Admin, db: AuthDatabase, request: Request):
    ids = [item.question_id for item in body]
    if len(ids) != len(set(ids)):
        raise ApiError(400, "DUPLICATE_QUESTION_ID", "문제 ID가 중복되었습니다.")
    with db.transaction():
        if db.execute("SELECT 1 FROM units WHERE unit_id = %s FOR NO KEY UPDATE", (unit_id,)).fetchone() is None:
            raise ApiError(404, "NOT_FOUND", "단원이 없습니다.")
        for item in body:
            inserted = db.execute(
                """INSERT INTO questions (question_id, unit_id, question_type, prompt, difficulty, is_active,
                    max_score, explanation, private_grading_material, choices, correct_choice, rubric, source_refs)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (question_id) DO NOTHING RETURNING question_id""",
                (item.question_id, unit_id, item.question_type, item.prompt, item.difficulty, item.is_active,
                 item.max_score, item.explanation, Jsonb(item.private_grading_material) if item.private_grading_material is not None else None,
                 Jsonb(item.choices) if item.choices is not None else None, item.correct_choice,
                 Jsonb(item.rubric) if item.rubric is not None else None, Jsonb(item.source_refs)),
            ).fetchone()
            if inserted is None:
                raise ApiError(409, "QUESTION_ID_EXISTS", f"이미 존재하는 문제 ID입니다: {item.question_id}")
        audit_change(db, admin, request, "question.import", unit_id, None, {"questionIds": ids, "created": len(ids)})
    db.commit()
    return ImportResult(created=len(ids), updated=0)
