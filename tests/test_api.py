from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from app.database import initialize
from app.main import app


def test_frontend_api_prefix_and_legacy_alias():
    with TestClient(app, follow_redirects=False) as client:
        paths = client.get("/openapi.json").json()["paths"]
        assert "post" in paths["/api/auth/login"]
        assert "post" in paths["/api/tutor/ask"]
        assert "post" in paths["/api/vision/events"]
        assert not any(path.startswith("/api/v1/") for path in paths)

        for prefix in ("/api", "/api/v1"):
            response = client.get(f"{prefix}/auth/me")
            assert response.status_code == 401
            assert response.json()["code"] == "UNAUTHORIZED"


@pytest.fixture
def client(monkeypatch):
    name = "test_" + uuid4().hex
    schema = sql.Identifier(name)
    with psycopg.connect(autocommit=True, connect_timeout=5) as db:
        if db.info.host not in {"localhost", "127.0.0.1", "::1"} or db.info.dbname != "lms":
            pytest.fail("테스트는 로컬 lms DB에서만 실행하세요.")
        db.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            db.execute(sql.SQL("SET search_path TO {}").format(schema))
            initialize(db)
            monkeypatch.setenv("PGOPTIONS", f"-c search_path={name}")
            with TestClient(app) as test_client:
                yield test_client
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_create_and_read_course(client):
    url = "/api/v1/courses"
    list_url = "/api/v1/examples/courses"
    assert client.get(list_url).json() == []
    response = client.post(url, json={"title": "  파이썬 기초  "})
    assert response.status_code == 201
    course = {"id": 1, "title": "파이썬 기초"}
    assert response.json() == course
    assert client.get(list_url).json() == [course]
    assert client.get(f"{url}/1").json() == course


def test_missing_course(client):
    assert client.get("/api/v1/courses/99").status_code == 404


def test_blank_title(client):
    assert client.post("/api/v1/courses", json={"title": "   "}).status_code == 422
