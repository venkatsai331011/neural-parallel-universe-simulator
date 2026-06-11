"""Prediction route"""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
router = APIRouter()

class PredictRequest(BaseModel):
    context: str
    target_year: int = 2050
    dimensions: List[str] = ["economy", "technology"]

@router.post("/")
async def predict(req: PredictRequest):
    return {
        "target_year": req.target_year,
        "predictions": {
            d: {"value": 75.0 + (req.target_year - 2024) * 0.3, "confidence": 0.72}
            for d in req.dimensions
        },
        "context": req.context,
    }
