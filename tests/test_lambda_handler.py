"""문서 처리 Lambda 핸들러 테스트. 로컬 lms DB(pgvector)가 필요하다. AWS는 가짜로 대신한다."""

import json
import os
from argparse import Namespace
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.rows import dict_row

import app.database  # noqa: F401  .env의 DB 접속 정보를 읽는다
from app.ai.rag import lambda_handler
from app.ai.rag.embedding import HashingEmbedder
from app.backend.admin import content_worker
from app.backend.auth import accounts

KEY = "raw/u1/doc 1.md"
BODY = "# 네트워크\n\n라우트 테이블은 서브넷의 경로를 정한다."


def message(key="raw/u1/doc+1.md", version="v1"):
    return json.dumps({"Records": [{"s3": {"bucket": {"name": "raw-bucket"}, "object": {"key": key, "versionId": version}}}]})


def event(*bodies):
    return {"Records": [{"body": body} for body in bodies]}


@pytest.fixture
def db(monkeypatch):
    schema = "test_lambda_" + uuid4().hex
    monkeypatch.setattr(accounts, "AUTH_SCHEMA", schema)
    for name in ("DB_SECRET_ARN", "OPENAI_SECRET_ARN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(lambda_handler, "LOOKUP_WAIT_SECONDS", 0)
    monkeypatch.setattr(content_worker, "read_markdown", lambda bucket, key, version: BODY)
    lambda_handler._load_secrets.cache_clear()
    config = Config("alembic.ini", cmd_opts=Namespace(x=[f"schema={schema}"]))
    config.set_main_option("path_separator", "os")
    with psycopg.connect(autocommit=True, connect_timeout=5, row_factory=dict_row) as connection:
        if connection.info.host not in {"localhost", "127.0.0.1", "::1"} or connection.info.dbname != "lms":
            pytest.fail("테스트는 로컬 lms DB에서만 실행하세요.")
        monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")
        try:
            command.upgrade(config, "head")
            connection.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
            connection.execute("INSERT INTO courses (course_id, title) VALUES ('saa', 'AWS')")
            connection.execute("INSERT INTO units (unit_id, course_id, sort_order, title) VALUES ('u1', 'saa', 1, '단원')")
            connection.execute("INSERT INTO documents (doc_id, unit_id, file_name) VALUES ('d1', 'u1', 'n.md')")
            yield connection
        finally:
            connection.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def add_version(db, status="pending"):
    db.execute(
        "INSERT INTO document_versions (doc_id, version, title, s3_key, s3_bucket, s3_version_id, status, updated_at) "
        "VALUES ('d1', 1, '네트워크', %s, 'raw-bucket', 'v1', %s, now())", (KEY, status))


def state(db):
    row = db.execute("SELECT status, attempts, embedding_model_id FROM document_versions").fetchone()
    chunks = db.execute("SELECT count(*) AS n FROM document_chunks").fetchone()["n"]
    return row["status"], row["attempts"], row["embedding_model_id"], chunks


def test_upload_event_chunks_and_embeds_the_pending_document_once(db):
    add_version(db)
    lambda_handler.handler(event(message()), None)
    assert state(db) == ("completed", 1, "hashing-v1", 1)
    lambda_handler.handler(event(message()), None)  # 같은 알림이 다시 와도 한 번만 처리한다
    assert state(db) == ("completed", 1, "hashing-v1", 1)


def test_setup_test_message_is_ignored(db):
    add_version(db)
    lambda_handler.handler(event(json.dumps({"Event": "s3:TestEvent", "Bucket": "raw-bucket"})), None)
    assert state(db)[0] == "pending"


def test_unknown_object_is_retried_by_raising(db):
    add_version(db)
    with pytest.raises(LookupError):
        lambda_handler.handler(event(message(version="other")), None)
    assert state(db) == ("pending", 0, None, 0)


def test_notification_that_arrives_before_the_commit_waits_for_the_row(db, monkeypatch):
    monkeypatch.setattr(lambda_handler.time, "sleep", lambda seconds: add_version(db))
    lambda_handler.handler(event(message()), None)
    assert state(db)[0] == "completed"


def test_processing_failure_marks_the_version_failed_and_consumes_the_message(db, monkeypatch):
    add_version(db)

    class Broken(HashingEmbedder):
        def embed(self, texts):
            raise TimeoutError

    monkeypatch.setattr(lambda_handler, "create_embedder", lambda: Broken())
    lambda_handler.handler(event(message()), None)
    assert state(db) == ("failed", 1, None, 0)


def test_secrets_fill_missing_environment_only(monkeypatch):
    values = {
        "db-arn": {"username": "lms_app", "password": "pw", "host": "from-secret", "port": 5432, "dbname": "lms"},
        "openai-arn": {"OPENAI_API_KEY": "sk-test"},
    }

    class Client:
        def get_secret_value(self, SecretId):
            return {"SecretString": json.dumps(values[SecretId])}

    monkeypatch.setattr(lambda_handler.boto3, "client", lambda name: Client())
    environment = {"DB_SECRET_ARN": "db-arn", "OPENAI_SECRET_ARN": "openai-arn", "PGHOST": "from-env"}
    monkeypatch.setattr(os, "environ", environment)
    lambda_handler._load_secrets.cache_clear()
    lambda_handler._load_secrets()
    lambda_handler._load_secrets.cache_clear()
    assert (environment["PGHOST"], environment["PGUSER"], environment["PGPORT"], environment["OPENAI_API_KEY"]) == (
        "from-env", "lms_app", "5432", "sk-test")
