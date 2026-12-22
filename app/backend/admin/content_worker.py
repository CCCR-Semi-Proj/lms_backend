import argparse
import json
import logging
from io import BytesIO
from time import sleep

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.ai.rag.chunking import ChunkingConfig, DocMeta, chunk_document, format_of
from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.factory import EmbeddingConfigError, create_embedder
from app.ai.settings import SettingsError, load_chunking
from app.backend.admin.content_storage import read_file, read_markdown
from app.backend.auth.accounts import AuthDatabase, use_auth_schema
from app.observability import configure_app_logging


JOB_QUERY = """
    SELECT v.doc_id, v.version, v.title, v.source_text, v.status, v.s3_bucket, v.s3_key, v.s3_version_id,
           d.unit_id, d.file_name, u.course_id
    FROM document_versions v
    JOIN documents d ON d.doc_id = v.doc_id
    JOIN units u ON u.unit_id = d.unit_id
"""


def process_next_content(db: AuthDatabase, embedder: Embedder, chunking: ChunkingConfig | None = None) -> bool:
    # A stopped worker rolls back the locked job and another worker can pick it up.
    with db.transaction():
        use_auth_schema(db)
        job = db.execute(
            JOB_QUERY + """
            WHERE (v.status = 'pending' AND v.s3_version_id IS NOT NULL)
               OR (v.status = 'processing' AND (v.source_text IS NOT NULL OR v.s3_version_id IS NOT NULL))
            ORDER BY v.updated_at, v.doc_id, v.version
            LIMIT 1 FOR NO KEY UPDATE OF v SKIP LOCKED
            """
        ).fetchone()
        if job is None:
            return False
        process_content_job(db, job, embedder, chunking)
        return True


def process_content_job(
    db: AuthDatabase, job: dict, embedder: Embedder, chunking: ChunkingConfig | None = None,
) -> None:
    """잠근 문서 버전 한 건을 청킹·임베딩해 저장한다. 호출한 쪽의 트랜잭션 안에서 부른다(Lambda 핸들러도 쓴다)."""
    key = (job["doc_id"], job["version"])
    if job["status"] == "pending":
        db.execute(
            "UPDATE document_versions SET status = 'processing', attempts = attempts + 1 "
            "WHERE doc_id = %s AND version = %s",
            key,
        )
    meta = DocMeta(
        doc_id=job["doc_id"], doc_version=job["version"], unit_id=job["unit_id"],
        course_id=job["course_id"], title=job["title"],
    )
    try:
        if job["s3_version_id"] is not None:
            if job["s3_key"].lower().endswith(".pdf"):
                from pypdf import PdfReader

                raw = read_file(job["s3_bucket"], job["s3_key"], job["s3_version_id"])
                source_text = [page.extract_text() or "" for page in PdfReader(BytesIO(raw)).pages]
                doc_format = "pdf"
            else:
                source_text = read_markdown(job["s3_bucket"], job["s3_key"], job["s3_version_id"])
                doc_format = "markdown"
        else:
            source_text = job["source_text"]
            doc_format = format_of(job["file_name"])
        # 마크다운은 형식 기본값(제목 단위)을 쓴다
        config = None if doc_format == "markdown" else chunking
        chunks = chunk_document(source_text, meta, doc_format=doc_format, config=config)
        if not chunks:
            raise ValueError("Document has no text chunks")
        vectors = np.asarray(embedder.embed([chunk.text for chunk in chunks]), dtype=float)
        if vectors.shape != (len(chunks), embedder.dimension) or not np.isfinite(vectors).all():
            raise ValueError("Invalid document embeddings")
    except Exception as exc:  # 임베딩 공급자 오류도 작업자를 죽이지 않고 실패로 남긴다(관리자가 재처리)
        logging.getLogger(__name__).error("content %s v%s failed: %s", *key, type(exc).__name__)
        db.execute(
            """
            UPDATE document_versions
            SET status = 'failed', error = '문서 전처리 또는 임베딩에 실패했습니다.', updated_at = clock_timestamp()
            WHERE doc_id = %s AND version = %s
            """,
            key,
        )
        return

    db.execute("DELETE FROM document_chunks WHERE doc_id = %s AND doc_version = %s", key)
    with db.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO document_chunks (doc_id, doc_version, chunk_no, body, embedding, unit_id, source)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    *key, chunk.chunk_no, chunk.text, json.dumps(vector.tolist(), allow_nan=False),
                    chunk.unit_id, Jsonb(chunk.source),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
    db.execute(
        """
        UPDATE document_versions
        SET status = 'completed', embedding_model_id = %s, error = NULL, updated_at = clock_timestamp()
        WHERE doc_id = %s AND version = %s
        """,
        (embedder.model_id, *key),
    )


def main() -> None:
    configure_app_logging()
    parser = argparse.ArgumentParser(description="Process queued learning documents.")
    parser.add_argument(
        "--local-embeddings", action="store_true",
        help="Use the local hashing embedder instead of LMS_EMBEDDING_MODEL.",
    )
    parser.add_argument("--once", action="store_true", help="Drain currently available documents and exit.")
    args = parser.parse_args()
    try:
        embedder = HashingEmbedder() if args.local_embeddings else create_embedder()
        chunking = load_chunking()
    except (EmbeddingConfigError, SettingsError) as exc:
        parser.error(str(exc))
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        try:
            while True:
                if not process_next_content(db, embedder, chunking):
                    if args.once:
                        return
                    sleep(1)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
