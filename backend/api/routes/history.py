"""History API route — /api/v1/history"""
from fastapi import APIRouter, Query
from typing import Optional

router = APIRouter()

SAMPLE_EVENTS = [
    {"year": 1776, "title": "American Declaration of Independence", "type": "political", "impact": 0.9},
    {"year": 1789, "title": "French Revolution", "type": "political", "impact": 0.95},
    {"year": 1844, "title": "Telegraph Invented", "type": "technology", "impact": 0.8},
    {"year": 1876, "title": "Telephone Invented", "type": "technology", "impact": 0.85},
    {"year": 1903, "title": "First Powered Flight", "type": "technology", "impact": 0.88},
    {"year": 1914, "title": "World War I Begins", "type": "conflict", "impact": 0.98},
    {"year": 1929, "title": "Great Depression", "type": "economic", "impact": 0.92},
    {"year": 1939, "title": "World War II Begins", "type": "conflict", "impact": 1.0},
    {"year": 1945, "title": "Atomic Bomb / End of WWII", "type": "scientific", "impact": 0.99},
    {"year": 1969, "title": "Moon Landing", "type": "scientific", "impact": 0.87},
    {"year": 1989, "title": "Fall of Berlin Wall", "type": "political", "impact": 0.93},
    {"year": 1991, "title": "World Wide Web Invented", "type": "technology", "impact": 0.97},
    {"year": 2001, "title": "September 11 Attacks", "type": "conflict", "impact": 0.90},
    {"year": 2007, "title": "iPhone Launched", "type": "technology", "impact": 0.85},
    {"year": 2008, "title": "Global Financial Crisis", "type": "economic", "impact": 0.88},
    {"year": 2020, "title": "COVID-19 Pandemic", "type": "social", "impact": 0.95},
]


@router.get("/events")
async def get_historical_events(
    year_from: Optional[int] = Query(None, ge=1700),
    year_to: Optional[int] = Query(None, le=2025),
    event_type: Optional[str] = None,
    limit: int = Query(50, le=200),
):
    """Return historical events with optional filters."""
    events = SAMPLE_EVENTS
    if year_from:
        events = [e for e in events if e["year"] >= year_from]
    if year_to:
        events = [e for e in events if e["year"] <= year_to]
    if event_type:
        events = [e for e in events if e["type"] == event_type]
    return {"events": events[:limit], "total": len(events)}


@router.get("/indicators")
async def get_economic_indicators(
    country: str = Query("WORLD"),
    indicator: str = Query("GDP"),
    year_from: int = Query(1960),
    year_to: int = Query(2023),
):
    """Return economic indicator time series (sample data)."""
    import math
    data = []
    for year in range(year_from, min(year_to + 1, 2024)):
        dt = year - 1960
        value = 10.0 * math.exp(0.03 * dt) + (dt % 7) * 0.5
        data.append({"year": year, "value": round(value, 2), "country": country, "indicator": indicator})
    return {"data": data, "country": country, "indicator": indicator}
