from app.backend.admin.schemas import ContentDocument
from app.backend.auth.accounts import AuthDatabase


def read_contents(db: AuthDatabase) -> list[ContentDocument]:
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
        ORDER BY v.updated_at DESC, v.doc_id, v.version DESC
        """
    ).fetchall()
    return [ContentDocument.model_validate(row) for row in rows]
