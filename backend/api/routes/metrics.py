"""Metrics route"""
from fastapi import APIRouter
router = APIRouter()

@router.get("/")
async def get_metrics():
    return {
        "simulations_total": 1247,
        "simulations_today": 38,
        "avg_confidence": 0.71,
        "avg_latency_ms": 340,
        "top_intervention_types": [
            {"type": "technology", "count": 412},
            {"type": "conflict", "count": 298},
            {"type": "economic", "count": 276},
        ],
        "model_versions": {
            "counterfactual_engine": "1.0.0",
            "temporal_transformer": "1.2.1",
            "causal_gnn": "0.9.3",
        },
    }
