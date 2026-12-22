from collections.abc import Iterator
from contextlib import contextmanager
from secrets import token_hex

from app.backend.admin.content_storage import stage_file, stage_markdown
from app.backend.admin.schemas import ContentDocument, RegisterContent
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError


def read_contents(
    db: AuthDatabase, doc_id: str | None = None, version: int | None = None,
) -> list[ContentDocument]:
    rows = db.execute(
        """
        SELECT v.doc_id AS "docId", d.file_name AS "fileName", v.title, u.course_id AS "courseId",
            u.unit_id AS "unitId", u.title AS "unitTitle", v.version, v.s3_key AS "s3Key",
            v.status, v.error, v.attempts, v.updated_at AS "updatedAt",
            (
                SELECT count(*) FROM document_chunks c WHERE c.doc_id = v.doc_id AND c.doc_version = v.version
            ) AS "chunkCount"
        FROM document_versions v
        JOIN documents d ON d.doc_id = v.doc_id
        JOIN units u ON u.unit_id = d.unit_id
        WHERE (%s::text IS NULL OR v.doc_id = %s) AND (%s::integer IS NULL OR v.version = %s)
        ORDER BY v.updated_at DESC, v.doc_id, v.version DESC
        """,
        (doc_id, doc_id, version, version),
    ).fetchall()
    return [ContentDocument.model_validate(row) for row in rows]


@contextmanager
def register_document(db: AuthDatabase, body: RegisterContent, pdf: bytes | None = None) -> Iterator[ContentDocument]:
    if not body.fileName:
        raise ApiError(400, "EMPTY_FILE", "파일명을 입력하세요.")
    if pdf is None and not body.body.strip():
        raise ApiError(400, "EMPTY_FILE", "문서 본문이 비어 있습니다.")

    # Lock the unit so two first registrations of the same file cannot create separate documents.
    unit = db.execute("SELECT 1 FROM units WHERE unit_id = %s FOR NO KEY UPDATE", (body.unitId,)).fetchone()
    if unit is None:
        raise ApiError(400, "INVALID_UNIT", "문서를 연결할 단원이 없습니다.")
    matches = db.execute(
        """
        SELECT doc_id FROM documents WHERE unit_id = %s AND file_name = %s
        ORDER BY doc_id LIMIT 2 FOR NO KEY UPDATE
        """,
        (body.unitId, body.fileName),
    ).fetchall()
    if len(matches) > 1:
        raise ApiError(409, "AMBIGUOUS_DOCUMENT", "같은 단원에 동일한 이름의 문서가 여러 개 있습니다.")
    doc_id = matches[0]["doc_id"] if matches else f"doc-{token_hex(16)}"
    version = db.execute(
        "SELECT coalesce(max(version), 0) + 1 AS version FROM document_versions WHERE doc_id = %s",
        (doc_id,),
    ).fetchone()["version"]
    key = f"raw/{body.unitId}/{doc_id}.{'pdf' if pdf is not None else 'md'}"
    staged = stage_file(key, pdf, "application/pdf") if pdf is not None else stage_markdown(key, body.body)
    with staged as (bucket, version_id):
        if not matches:
            db.execute(
                "INSERT INTO documents (doc_id, unit_id, file_name) VALUES (%s, %s, %s)",
                (doc_id, body.unitId, body.fileName),
            )
        db.execute(
            """
            INSERT INTO document_versions (doc_id, version, title, s3_key, s3_bucket, s3_version_id, status, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending', clock_timestamp())
            """,
            (doc_id, version, body.title or body.fileName, key, bucket, version_id),
        )
        (result,) = read_contents(db, doc_id, version)
        yield result


def reprocess_document(db: AuthDatabase, doc_id: str) -> tuple[ContentDocument, ContentDocument]:
    # Use the same document lock as registration to determine the latest version.
    doc = db.execute("SELECT 1 FROM documents WHERE doc_id = %s FOR NO KEY UPDATE", (doc_id,)).fetchone()
    if doc is None:
        raise ApiError(404, "NOT_FOUND", "문서를 찾을 수 없습니다.")
    latest = db.execute(
        """
        SELECT version, status, (source_text IS NOT NULL OR s3_version_id IS NOT NULL) AS has_source
        FROM document_versions WHERE doc_id = %s
        ORDER BY version DESC LIMIT 1 FOR NO KEY UPDATE
        """,
        (doc_id,),
    ).fetchone()
    if latest is None:
        raise ApiError(404, "NOT_FOUND", "문서 버전을 찾을 수 없습니다.")
    if latest["status"] in {"pending", "processing"}:
        raise ApiError(409, "ALREADY_PROCESSING", "이미 처리 중인 문서입니다.")
    if latest["status"] != "failed":
        raise ApiError(409, "CONTENT_NOT_FAILED", "처리에 실패한 최신 버전만 재처리할 수 있습니다.")
    if not latest["has_source"]:
        raise ApiError(409, "CONTENT_SOURCE_UNAVAILABLE", "재처리에 사용할 원본 본문을 찾을 수 없습니다.")

    version = latest["version"]
    (before,) = read_contents(db, doc_id, version)
    db.execute(
        """
        UPDATE document_versions SET status = 'processing', attempts = attempts + 1, error = NULL,
            updated_at = clock_timestamp()
        WHERE doc_id = %s AND version = %s
        """,
        (doc_id, version),
    )
    (after,) = read_contents(db, doc_id, version)
    return before, after
