from fastapi import APIRouter

from app.backend.admin.router import router as admin_router
from app.backend.assessment.exams import router as exams_router
from app.backend.assessment.router import router as assessment_router
from app.backend.auth.router import router as auth_router
from app.backend.hitl.router import router as hitl_router
from app.backend.learning.courses import router as course_examples_router
from app.backend.learning.router import router as learning_router

router = APIRouter()
router.include_router(admin_router)
router.include_router(assessment_router)
router.include_router(exams_router)
router.include_router(auth_router)
router.include_router(hitl_router)
router.include_router(learning_router)
router.include_router(course_examples_router)
