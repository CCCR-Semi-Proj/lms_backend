"""문서 업로드를 처리하는 Lambda 함수: S3 업로드 알림 → SQS → 여기 → 청킹·임베딩 → RDS.

업로드 API가 S3에 원본을 올리고 document_versions에 pending 행을 만든다. 알림의 버킷·키·버전 ID로 그 행을 찾아
content_worker와 같은 처리(process_content_job)를 한다. 키 형식은 해석하지 않는다.

환경 변수
- DB_SECRET_ARN: Secrets Manager의 DB 접속 비밀값 {"username", "password", "host", "port", "dbname"}
- OPENAI_SECRET_ARN: {"OPENAI_API_KEY": "..."}
- PGHOST, PGDATABASE, PGOPTIONS, LMS_EMBEDDING_MODEL, LMS_EMBEDDING_DIMENSION, LMS_CHUNK_*: api와 같은 값
- 직접 넣은 환경 변수가 있으면 비밀값보다 우선한다

실패 처리
- 임베딩 등 문서 처리 실패: 버전을 failed로 남기고 메시지는 지운다(관리자가 재처리).
- 행이 없음, DB 연결 실패, 모르는 메시지: 예외를 올려 SQS가 다시 보낸다. 계속 실패하면 DLQ로 간다.
"""

import json
import logging
import os
import time
from functools import lru_cache
from urllib.parse import unquote_plus

import boto3
import psycopg
from psycopg.rows import dict_row

from app.ai.rag.chunking import ChunkingConfig
from app.ai.rag.embedding import Embedder
from app.ai.rag.factory import create_embedder
from app.ai.settings import load_chunking
from app.backend.admin.content_worker import JOB_QUERY, process_content_job
from app.backend.auth.accounts import use_auth_schema
from app.observability import configure_app_logging

# 업로드 API는 S3에 올린 뒤에 커밋하므로 알림이 먼저 올 수 있다. SQS 재전달은 몇 분 뒤라 잠깐 기다려 본다
LOOKUP_ATTEMPTS = 5
LOOKUP_WAIT_SECONDS = 1.0

_log = logging.getLogger(__name__)


def handler(event: dict, context: object) -> None:
    configure_app_logging()
    _load_secrets()
    embedder, chunking = create_embedder(), load_chunking()
    for record in event["Records"]:
        for bucket, key, version_id in _uploaded_objects(record["body"]):
            with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
                process_upload(db, bucket, key, version_id, embedder, chunking)


def process_upload(
    db: psycopg.Connection, bucket: str, key: str, version_id: str, embedder: Embedder,
    chunking: ChunkingConfig | None = None,
) -> None:
    """업로드 객체 하나에 해당하는 문서 버전을 처리한다. 이미 처리한 버전은 건너뛴다(알림은 두 번 올 수 있다)."""
    for attempt in range(1, LOOKUP_ATTEMPTS + 1):
        with db.transaction():
            use_auth_schema(db)
            job = db.execute(
                JOB_QUERY + " WHERE v.s3_bucket = %s AND v.s3_key = %s AND v.s3_version_id = %s FOR NO KEY UPDATE OF v",
                (bucket, key, version_id),
            ).fetchone()
            if job is not None:
                if job["status"] in ("pending", "processing"):
                    process_content_job(db, job, embedder, chunking)
                else:
                    _log.info("content %s v%s already %s", job["doc_id"], job["version"], job["status"])
                return
        if attempt < LOOKUP_ATTEMPTS:
            time.sleep(LOOKUP_WAIT_SECONDS)
    raise LookupError(f"no document version for s3://{bucket}/{key}")


def _uploaded_objects(body: str) -> list[tuple[str, str, str]]:
    """SQS 메시지 본문(S3 알림)에서 (버킷, 키, 버전 ID)를 읽는다. 알림 설정 때 오는 시험 메시지는 건너뛴다."""
    message = json.loads(body)
    if message.get("Event") == "s3:TestEvent":
        return []
    return [
        (r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"]), r["s3"]["object"]["versionId"])
        for r in message["Records"]
    ]


@lru_cache(maxsize=1)
def _load_secrets() -> None:
    """비밀값을 환경 변수로 옮긴다. 실행 환경이 살아 있는 동안 한 번만 읽는다(실패하면 다음 호출에서 다시 읽는다)."""
    db_arn = os.environ.get("DB_SECRET_ARN", "").strip()
    openai_arn = os.environ.get("OPENAI_SECRET_ARN", "").strip()
    if not db_arn and not openai_arn:
        return
    client = boto3.client("secretsmanager")

    def read(arn: str) -> dict:
        return json.loads(client.get_secret_value(SecretId=arn)["SecretString"])

    values: dict[str, object] = {}
    if db_arn:
        secret = read(db_arn)
        values.update(
            PGUSER=secret["username"], PGPASSWORD=secret["password"], PGHOST=secret.get("host"),
            PGPORT=secret.get("port"), PGDATABASE=secret.get("dbname"),
        )
    if openai_arn:
        values["OPENAI_API_KEY"] = read(openai_arn)["OPENAI_API_KEY"]
    for name, value in values.items():
        if value and not os.environ.get(name):
            os.environ[name] = str(value)
