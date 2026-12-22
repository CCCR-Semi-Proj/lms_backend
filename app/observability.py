import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter

from fastapi import Request
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Histogram
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.backend.errors import get_request_id
from app.tracing import current_trace_id

_FIELDS = ("request_id", "user_id", "thread_id", "trace_id", "approval_id", "exam_session_id")
_request_state: ContextVar[dict | None] = ContextVar("request_log_state", default=None)
_log = logging.getLogger(__name__)

# Prometheus 지표(GET /metrics). route는 경로 템플릿만 써서 라벨 수가 늘지 않게 한다.
HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ("method", "route", "status"))
HTTP_DURATION = Histogram("http_request_duration_seconds", "HTTP request duration", ("method", "route"))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        state = _request_state.get() or {}
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **{field: state.get(field) for field in _FIELDS},
        }
        entry["trace_id"] = entry["trace_id"] or current_trace_id()
        for field in ("method", "route", "status_code", "duration_ms"):
            if field in record.__dict__:
                entry[field] = record.__dict__[field]
        return json.dumps(entry, ensure_ascii=True)


def configure_app_logging() -> None:
    logger = logging.getLogger("app")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(handler.name == "app_stdout_json" for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.name = "app_stdout_json"
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = get_request_id(Request(scope))
        context = _request_state.set(scope["state"])
        started = perf_counter()
        status = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-Id"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            try:
                route = getattr(scope.get("route"), "path", None)
                elapsed = perf_counter() - started
                HTTP_REQUESTS.labels(scope["method"], route or "unmatched", str(status)).inc()
                HTTP_DURATION.labels(scope["method"], route or "unmatched").observe(elapsed)
                _log.log(
                    logging.ERROR if status >= 500 else logging.INFO,
                    "HTTP request",
                    extra={
                        "method": scope["method"],
                        "route": route,
                        "status_code": status,
                        "duration_ms": round(elapsed * 1000, 2),
                    },
                )
            finally:
                _request_state.reset(context)


async def internal_error(request: Request, exc: Exception) -> PlainTextResponse:
    return PlainTextResponse(
        "Internal Server Error", status_code=500, headers={"X-Request-Id": get_request_id(request)}
    )
