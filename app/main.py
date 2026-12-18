from fastapi import FastAPI

from app.ai.router import router as ai_router
from app.backend.router import router as backend_router
from app.safety.router import router as safety_router

app = FastAPI(title="LMS API", version="0.1.0")
for router in (backend_router, ai_router, safety_router):
    app.include_router(router, prefix="/api/v1")


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}
