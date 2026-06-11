"""Health check route"""
from fastapi import APIRouter
from datetime import datetime
router = APIRouter()

@router.get("/")
async def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat(), "version": "1.0.0"}

@router.get("/ready")
async def readiness():
    return {"ready": True}
