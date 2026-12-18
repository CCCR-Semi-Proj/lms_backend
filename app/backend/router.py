from fastapi import APIRouter

from app.backend.learning.courses import router as courses_router

router = APIRouter()
router.include_router(courses_router)
