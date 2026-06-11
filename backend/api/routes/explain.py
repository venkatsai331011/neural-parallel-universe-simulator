"""Explainability route"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
router = APIRouter()

class ExplainRequest(BaseModel):
    simulation_id: str
    dimension: str = "economy"
    year: int = 2050

@router.post("/")
async def explain_simulation(req: ExplainRequest):
    return {
        "simulation_id": req.simulation_id,
        "dimension": req.dimension,
        "year": req.year,
        "explanation": {
            "causal_chain": [
                "Intervention triggered primary effect on technology dimension",
                "Technology growth accelerated economic productivity (+15%)",
                "Higher productivity increased education investment (+8%)",
                "Education gains fed back into technology innovation loop",
            ],
            "confidence": 0.78,
            "key_assumptions": [
                "Linear propagation model with second-order interactions",
                "Historical growth rates used as baseline",
                "No catastrophic events assumed in simulation window",
            ],
            "counterfactual_comparison": {
                "baseline_value": 82.4,
                "counterfactual_value": 94.7,
                "delta": 12.3,
                "delta_percent": 14.9,
            },
        },
    }
