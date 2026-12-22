import json
import logging
from contextlib import contextmanager
from io import StringIO
from unittest.mock import Mock

import psycopg
from fastapi.testclient import TestClient

from app.backend.auth import router as auth
from app.backend.auth.accounts import User, get_auth_db
from app.main import app
from app.observability import JsonFormatter


def test_health_probes(monkeypatch):
    db = Mock(spec=psycopg.Connection)

    @contextmanager
    def connect(**kwargs):
        yield db

    probe_connection = Mock(side_effect=connect)
    monkeypatch.setattr(psycopg, "connect", probe_connection)

    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        probe_connection.assert_not_called()
        assert client.get("/readyz").json() == {"status": "ok"}
        db.execute.assert_called_once_with("SELECT 1")

        def unavailable(**kwargs):
            raise psycopg.OperationalError("unavailable")

        monkeypatch.setattr(psycopg, "connect", unavailable)
        assert client.get("/healthz").status_code == 200
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}


def test_response_and_logs_share_request_id_on_errors(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(psycopg, "connect", fail)
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    logger.addHandler(handler)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            missing = client.get("/missing", headers={"X-Request-Id": "req-forwarded"})
            failed = client.get("/readyz")
    finally:
        logger.removeHandler(handler)

    assert missing.status_code == 404
    assert missing.headers["X-Request-Id"] == "req-forwarded"
    assert failed.status_code == 500
    generated = failed.headers["X-Request-Id"]
    assert generated.startswith("req_")
    missing_log, failed_log = map(json.loads, stream.getvalue().splitlines())
    assert missing_log["request_id"] == "req-forwarded"
    assert failed_log["request_id"] == generated
    assert failed_log["status_code"] == 500
    assert failed_log["route"] == "/readyz"
    for name in ("user_id", "thread_id", "trace_id", "approval_id", "exam_session_id"):
        assert failed_log[name] is None


def test_authenticated_user_is_logged_only_for_the_current_request(monkeypatch):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    logger.addHandler(handler)
    monkeypatch.setitem(app.dependency_overrides, get_auth_db, lambda: None)
    monkeypatch.setitem(app.dependency_overrides, auth.get_token_subject, lambda: "learner")
    user = User(id="learner", name="Learner", email="learner@example.test", role="learner", courseIds=[])
    monkeypatch.setattr(
        auth, "get_active_user", lambda db, user_id: user
    )
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/auth/me").status_code == 200
            assert client.get("/healthz").status_code == 200
    finally:
        logger.removeHandler(handler)

    authenticated, anonymous = map(json.loads, stream.getvalue().splitlines())
    assert authenticated["user_id"] == "learner"
    assert anonymous["user_id"] is None


def test_metrics_counts_requests_by_route_template():
    with TestClient(app) as client:
        client.get("/healthz")
        response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'http_requests_total{method="GET",route="/healthz",status="200"}' in response.text
    assert "http_request_duration_seconds_bucket" in response.text
