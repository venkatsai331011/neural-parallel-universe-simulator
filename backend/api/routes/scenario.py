"""Scenario route"""
from fastapi import APIRouter
router = APIRouter()

@router.get("/")
async def list_scenarios():
    return {"scenarios": [], "message": "Use POST /api/v1/simulate to create scenarios"}

@router.get("/templates")
async def scenario_templates():
    return {
        "templates": [
            {"id": "tech-early", "name": "Early Technology", "intervention_type": "technology"},
            {"id": "pop-surge", "name": "Population Surge", "intervention_type": "population"},
            {"id": "conflict-avoided", "name": "Conflict Avoided", "intervention_type": "conflict"},
            {"id": "econ-collapse", "name": "Economic Collapse", "intervention_type": "economic"},
        ]
    }
