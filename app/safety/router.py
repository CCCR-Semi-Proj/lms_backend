from fastapi import APIRouter

from app.safety.vision.router import router as vision_router

router = APIRouter()
router.include_router(vision_router)
