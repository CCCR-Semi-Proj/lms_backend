import argparse
import logging
import json
from time import sleep

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.ai.rag.chunking import ChunkingConfig, DocMeta, chunk_document, format_of
from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.factory import EmbeddingConfigError, create_embedder
from app.ai.settings import SettingsError, load_chunking
from app.backend.auth.accounts import AuthDatabase, use_auth_schema


def process_next_content(db: AuthDatabase, embedder: Embedder, chunking: ChunkingConfig | None = None) -> bool:
    # Processing status is the durable queue; a stopped worker rolls back the locked version.
    with db.transaction():
        use_auth_schema(db)
        job = db.execute(
            """
            SELECT v.doc_id, v.version, v.title, v.source_text, d.unit_id, d.file_name, u.course_id
            FROM document_versions v
            JOIN documents d ON d.doc_id = v.doc_id
            JOIN units u ON u.unit_id = d.unit_id
            WHERE v.status = 'processing' AND v.source_text IS NOT NULL
            ORDER BY v.updated_at, v.doc_id, v.version
            LIMIT 1 FOR NO KEY UPDATE OF v SKIP LOCKED
            """
        ).fetchone()
        if job is None:
            return False

        key = (job["doc_id"], job["version"])
        meta = DocMeta(
            doc_id=job["doc_id"], doc_version=job["version"], unit_id=job["unit_id"],
            course_id=job["course_id"], title=job["title"],
        )
        try:
            doc_format = format_of(job["file_name"])
            # 마크다운은 형식 기본값(제목 단위)을 쓴다
            config = None if doc_format == "markdown" else chunking
            chunks = chunk_document(job["source_text"], meta, doc_format=doc_format, config=config)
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
            return True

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
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Process staged Markdown in the local development database.")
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
