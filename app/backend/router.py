from fastapi import APIRouter

from app.backend.auth.router import router as auth_router
from app.backend.learning.courses import router as courses_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(courses_router)
