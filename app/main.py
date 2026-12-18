from fastapi import FastAPI

from app.api.courses import router as courses_router

app = FastAPI(title="LMS API", version="0.1.0")
app.include_router(courses_router, prefix="/api/v1")


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}
