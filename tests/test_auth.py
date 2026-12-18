import sys
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from secrets import token_urlsafe
from uuid import uuid4

import jwt
import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from psycopg import sql

from app.backend.auth import accounts, bootstrap_admin
from app.backend.auth.security import JWT_ALGORITHM, password_hash
from app.main import app

PASSWORD = "example-test-account-password"
LEARNER_EMAIL = "learner@lms.test"
LOGIN = "/api/v1/auth/login"
ME = "/api/v1/auth/me"


@pytest.fixture
def auth(monkeypatch):
    schema = "test_auth_" + uuid4().hex
    key = token_urlsafe(32)
    monkeypatch.setenv("JWT_SECRET_KEY", key)
    monkeypatch.setenv("JWT_ACCESS_TOKEN_TTL_MINUTES", "120")
    monkeypatch.setattr(accounts, "AUTH_SCHEMA", schema)
    config = Config("alembic.ini", cmd_opts=Namespace(x=[f"schema={schema}"]))
    config.set_main_option("path_separator", "os")

    with psycopg.connect(autocommit=True, connect_timeout=5) as db:
        if db.info.host not in {"localhost", "127.0.0.1", "::1"} or db.info.dbname != "lms":
            pytest.fail("테스트는 로컬 lms DB에서만 실행하세요.")
        try:
            command.upgrade(config, "head")
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            db.execute(
                """
                INSERT INTO users (user_id, email, name, role, password_hash)
                VALUES ('learner', %s, '수강생', 'learner', %s)
                """,
                (LEARNER_EMAIL, password_hash.hash(PASSWORD)),
            )
            db.execute("INSERT INTO courses (course_id, title) VALUES ('saa', 'AWS SAA')")
            db.execute("INSERT INTO course_memberships VALUES ('learner', 'saa')")
            with TestClient(app) as client:
                yield client, db, key
        finally:
            db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_login_and_me_reflect_current_course_membership(auth):
    client, db, _ = auth
    response = client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    user = {"id": "learner", "name": "수강생", "email": LEARNER_EMAIL, "role": "learner", "courseIds": ["saa"]}
    assert response.json()["user"] == user
    assert db.execute("SELECT last_login_at FROM users WHERE user_id = 'learner'").fetchone()[0]

    headers = bearer(response.json()["token"])
    me = client.get(ME, headers=headers)
    assert me.status_code == 200
    assert me.json() == user
    db.execute("DELETE FROM course_memberships WHERE user_id = 'learner'")
    assert client.get(ME, headers=headers).json() == {**user, "courseIds": []}


def test_invalid_credentials_and_deactivated_account(auth):
    client, db, _ = auth
    headers = {"X-Request-Id": "req_3f1c9a0b2d4e5f60"}
    wrong_password = client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": "wrong"}, headers=headers)
    missing_user = client.post(LOGIN, json={"email": "missing@lms.test", "password": PASSWORD}, headers=headers)
    assert wrong_password.status_code == missing_user.status_code == 401
    assert wrong_password.json() == missing_user.json() == {
        "code": "INVALID_CREDENTIALS",
        "message": "이메일 또는 비밀번호가 올바르지 않습니다.",
        "request_id": headers["X-Request-Id"],
    }
    assert db.execute("SELECT last_login_at FROM users WHERE user_id = 'learner'").fetchone() == (None,)

    token = client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD}).json()["token"]
    db.execute("UPDATE users SET active = false WHERE user_id = 'learner'")
    disabled_login = client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD})
    disabled_token = client.get(ME, headers=bearer(token))
    assert disabled_login.status_code == disabled_token.status_code == 401
    assert disabled_login.json()["code"] == "INVALID_CREDENTIALS"
    assert disabled_token.json()["code"] == "UNAUTHORIZED"


def test_missing_expired_and_bad_signature_tokens(auth):
    client, _, key = auth
    valid_token = client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD}).json()["token"]
    claims = jwt.decode(valid_token, options={"verify_signature": False})
    now = datetime.now(timezone.utc)
    expired = jwt.encode(
        {**claims, "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1)},
        key,
        algorithm=JWT_ALGORITHM,
    )
    bad_signature = jwt.encode(claims, token_urlsafe(32), algorithm=JWT_ALGORITHM)
    for headers in ({}, bearer(expired), bearer(bad_signature), bearer("mock.learner")):
        response = client.get(ME, headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert response.json()["code"] == "UNAUTHORIZED"


def test_bootstrap_creates_admin_without_replacing_existing_account(auth, monkeypatch):
    client, db, _ = auth
    email = "admin@lms.test"
    monkeypatch.setattr(sys, "argv", ["bootstrap_admin", "--email", email, "--name", "관리자"])
    monkeypatch.setattr(bootstrap_admin, "getpass", lambda _: PASSWORD)
    bootstrap_admin.main()
    db.execute("INSERT INTO course_memberships VALUES ('u-admin-1', 'saa')")

    monkeypatch.setattr(bootstrap_admin, "getpass", lambda _: "different-admin-password")
    with pytest.raises(SystemExit) as duplicate:
        bootstrap_admin.main()
    assert duplicate.value.code == 1

    response = client.post(LOGIN, json={"email": email, "password": PASSWORD})
    assert response.status_code == 200
    user = response.json()["user"]
    assert user == {"id": "u-admin-1", "name": "관리자", "email": email, "role": "admin", "courseIds": []}
    assert client.get(ME, headers=bearer(response.json()["token"])).json() == user


def test_learning_lists_only_enrolled_courses_and_checks_current_role(auth):
    client, db, _ = auth
    db.execute("INSERT INTO courses VALUES ('other', '다른 과목')")
    courses = "/api/v1/courses"
    units = f"{courses}/saa/units"
    headers = bearer(client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD}).json()["token"])

    for url in (courses, units):
        response = client.get(url)
        assert response.status_code == 401
        assert response.json()["code"] == "UNAUTHORIZED"
    assert client.get(courses, headers=headers).json() == [{"id": "saa", "title": "AWS SAA"}]
    assert client.get(units, headers=headers).json() == []

    db.execute("DELETE FROM course_memberships WHERE user_id = 'learner'")
    assert client.get(courses, headers=headers).json() == []
    response = client.get(units, headers={**headers, "X-Request-Id": "req_learning_test"})
    assert response.status_code == 403
    assert response.json()["code"] == "NOT_ENROLLED"
    assert response.json()["request_id"] == "req_learning_test"
    audit = db.execute(
        "SELECT actor_user_id, action, target_type, target_id, request_id FROM audit_logs"
    ).fetchone()
    assert audit == ("learner", "access.denied", "course", "saa", "req_learning_test")

    db.execute("UPDATE users SET role = 'instructor' WHERE user_id = 'learner'")
    for url in (courses, units):
        response = client.get(url, headers=headers)
        assert response.status_code == 403
        assert response.json()["code"] == "FORBIDDEN_ROLE"


def test_unit_list_and_detail_track_only_the_current_learners_completions(auth):
    client, db, _ = auth
    db.execute(
        """
        INSERT INTO units (unit_id, course_id, sort_order, title, summary)
        VALUES ('u2', 'saa', 2, '두 번째 단원', NULL), ('u1', 'saa', 1, '첫 단원', '요약');
        INSERT INTO documents VALUES ('doc', 'u1', 'first.md');
        INSERT INTO document_versions (doc_id, version, title, s3_key, status, updated_at)
        VALUES ('doc', 1, '원본 제목', 'first.md', 'completed', now()),
            ('doc', 2, '개정 제목', 'second.md', 'completed', now());
        INSERT INTO sections (section_id, unit_id, doc_id, doc_version, kind, sort_order, title, body)
        VALUES ('s2', 'u1', 'doc', 1, 'lesson', 1, '앞 섹션', E'## 소제목\\n- 첫 항목'),
            ('s1', 'u1', 'doc', 2, 'reference', 2, '뒤 섹션', '본문');
        INSERT INTO users (user_id, email, name, role, password_hash)
        SELECT 'other', 'other@lms.test', '다른 수강생', 'learner', password_hash
        FROM users WHERE user_id = 'learner';
        INSERT INTO section_completions VALUES ('other', 's2', now()), ('learner', 's1', now());
        """
    )
    headers = bearer(client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD}).json()["token"])
    url = "/api/v1/courses/saa/units"
    response = client.get(url, headers=headers)
    assert response.status_code == 200
    first = {
        "id": "u1", "courseId": "saa", "sortOrder": 1, "title": "첫 단원", "summary": "요약",
        "sectionCount": 2, "completedSectionIds": ["s1"], "completed": False,
    }
    empty = {
        "id": "u2", "courseId": "saa", "sortOrder": 2, "title": "두 번째 단원", "summary": None,
        "sectionCount": 0, "completedSectionIds": [], "completed": False,
    }
    assert response.json() == [first, empty]
    sections = [
        {
            "id": "s2", "sortOrder": 1, "kind": "lesson", "title": "앞 섹션", "body": "## 소제목\n- 첫 항목",
            "source": {"docId": "doc", "docVersion": 1, "title": "원본 제목"},
        },
        {
            "id": "s1", "sortOrder": 2, "kind": "reference", "title": "뒤 섹션", "body": "본문",
            "source": {"docId": "doc", "docVersion": 2, "title": "개정 제목"},
        },
    ]
    detail = client.get("/api/v1/units/u1", headers=headers)
    assert detail.status_code == 200
    assert detail.json() == {**first, "sections": sections}
    assert client.get("/api/v1/units/u2", headers=headers).json() == {**empty, "sections": []}

    db.execute("INSERT INTO section_completions VALUES ('learner', 's2', now())")
    completed = {**first, "completedSectionIds": ["s2", "s1"], "completed": True}
    assert client.get(url, headers=headers).json() == [
        completed,
        empty,
    ]
    assert client.get("/api/v1/units/u1", headers=headers).json() == {**completed, "sections": sections}


def test_unit_detail_checks_authentication_role_and_enrollment(auth):
    client, db, _ = auth
    db.execute("INSERT INTO units (unit_id, course_id, sort_order, title) VALUES ('u1', 'saa', 1, '단원')")
    url = "/api/v1/units/u1"
    headers = bearer(client.post(LOGIN, json={"email": LEARNER_EMAIL, "password": PASSWORD}).json()["token"])
    response = client.get(url)
    assert response.status_code == 401
    assert response.json()["code"] == "UNAUTHORIZED"

    response = client.get("/api/v1/units/unknown", headers=headers)
    assert response.status_code == 404
    assert response.json()["code"] == "NOT_FOUND"

    db.execute("DELETE FROM course_memberships WHERE user_id = 'learner'")
    response = client.get(url, headers=headers)
    assert response.status_code == 403
    assert response.json()["code"] == "NOT_ENROLLED"
    request_id = response.json()["request_id"]
    assert request_id.startswith("req_")
    audit = db.execute(
        "SELECT actor_user_id, action, target_type, target_id, request_id FROM audit_logs"
    ).fetchone()
    assert audit == ("learner", "access.denied", "unit", "u1", request_id)

    db.execute("UPDATE users SET role = 'instructor' WHERE user_id = 'learner'")
    response = client.get(url, headers=headers)
    assert response.status_code == 403
    assert response.json()["code"] == "FORBIDDEN_ROLE"
