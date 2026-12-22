import psycopg
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.ai.router import router as ai_router
from app.backend.router import router as backend_router
from app.observability import RequestLoggingMiddleware, configure_app_logging, internal_error
from app.safety.router import router as safety_router
from app.tracing import configure_tracing

configure_app_logging()
app = FastAPI(title="LMS API", version="0.1.0")
app.add_middleware(RequestLoggingMiddleware)
app.add_exception_handler(500, internal_error)
for router in (backend_router, ai_router, safety_router):
    app.include_router(router, prefix="/api")
    app.include_router(router, prefix="/api/v1", include_in_schema=False)

configure_tracing(app)


@app.get("/health", tags=["health"])
@app.get("/healthz", tags=["health"])
def health():
    return {"status": "ok"}


@app.get("/readyz", tags=["health"], responses={503: {"description": "Database unavailable"}})
def readiness(response: Response):
    try:
        with psycopg.connect(connect_timeout=2, options="-c statement_timeout=2000", autocommit=True) as db:
            db.execute("SELECT 1")
    except psycopg.Error:
        response.status_code = 503
        return {"status": "unavailable"}
    return {"status": "ok"}


# Prometheus 수집용. ALB는 /api와 / 만 api·web으로 보내므로 외부에는 열리지 않는다.
@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
