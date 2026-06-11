"""Timeline API route — /api/v1/timeline"""
from fastapi import APIRouter, HTTPException, Query
from typing import Optional, List
from pydantic import BaseModel

router = APIRouter()

PRESET_TIMELINES = [
    {
        "id": "internet-1950",
        "name": "Internet Invented in 1950",
        "description": "What if the internet had been invented 40 years earlier?",
        "intervention_type": "technology",
        "intervention_year": 1950,
        "magnitude": 0.9,
        "tags": ["technology", "communication", "economy"],
    },
    {
        "id": "no-smartphones",
        "name": "Smartphones Never Invented",
        "description": "An alternate world without mobile internet devices.",
        "intervention_type": "technology",
        "intervention_year": 2007,
        "magnitude": -0.85,
        "tags": ["technology", "social", "communication"],
    },
    {
        "id": "india-2b",
        "name": "India Reaches 2 Billion in 1990",
        "description": "What if India's population hit 2 billion by 1990?",
        "intervention_type": "population",
        "intervention_year": 1990,
        "magnitude": 0.75,
        "tags": ["population", "economy", "environment"],
    },
    {
        "id": "no-ww2",
        "name": "World War II Never Happened",
        "description": "The world without the Second World War.",
        "intervention_type": "conflict",
        "intervention_year": 1939,
        "magnitude": -1.0,
        "tags": ["conflict", "politics", "economy"],
    },
    {
        "id": "clean-energy-1970",
        "name": "Clean Energy Breakthrough in 1970",
        "description": "What if fusion power became viable in 1970?",
        "intervention_type": "scientific",
        "intervention_year": 1970,
        "magnitude": 0.95,
        "tags": ["energy", "environment", "economy"],
    },
    {
        "id": "no-cold-war",
        "name": "Cold War Ended in 1955",
        "description": "What if the Cold War ended 35 years early?",
        "intervention_type": "political",
        "intervention_year": 1955,
        "magnitude": 0.80,
        "tags": ["politics", "technology", "economy"],
    },
]


@router.get("/presets")
async def get_preset_timelines():
    """Return a list of pre-built scenario presets."""
    return {"presets": PRESET_TIMELINES, "total": len(PRESET_TIMELINES)}


@router.get("/presets/{preset_id}")
async def get_preset_timeline(preset_id: str):
    """Get a specific preset by ID."""
    preset = next((p for p in PRESET_TIMELINES if p["id"] == preset_id), None)
    if not preset:
        raise HTTPException(status_code=404, detail="Preset not found")
    return preset


@router.get("/compare")
async def compare_timelines(
    timeline_ids: List[str] = Query(...),
):
    """Return comparison metadata for multiple simulation IDs."""
    return {
        "message": "Comparison endpoint — provide simulation_ids to compare",
        "requested_ids": timeline_ids,
    }
