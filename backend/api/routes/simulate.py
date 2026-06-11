"""
Simulation API endpoints — /api/v1/simulate
"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, field_validator
import uuid
import structlog

from database.connection import get_db
from database.models import Scenario, Simulation
from services.counterfactual_engine import (
    CounterfactualRealityEngine,
    Intervention,
    InterventionType,
)
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)
router = APIRouter()

cre = CounterfactualRealityEngine(seed=42)


class SimulationRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=255)
    description: Optional[str] = Field(None, max_length=2000)
    intervention_type: InterventionType
    intervention_year: int = Field(..., ge=1800, le=2024)
    intervention_description: str = Field(..., min_length=10, max_length=500)
    magnitude: float = Field(..., ge=-1.0, le=1.0)
    affected_regions: list[str] = Field(default_factory=lambda: ["global"])
    start_year: int = Field(default=1900, ge=1800, le=2024)
    end_year: int = Field(default=2050, ge=2024, le=2150)
    parameters: dict = Field(default_factory=dict)

    @field_validator("end_year")
    @classmethod
    def end_after_start(cls, v, info):
        if "start_year" in info.data and v <= info.data["start_year"]:
            raise ValueError("end_year must be after start_year")
        return v


class SimulationResponse(BaseModel):
    simulation_id: str
    scenario_id: str
    status: str
    message: str


@router.post("/", response_model=SimulationResponse)
async def create_simulation(
    request: SimulationRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Create and immediately run a counterfactual simulation.
    Returns the simulation result with full timeline data.
    """
    scenario_id = str(uuid.uuid4())
    simulation_id = str(uuid.uuid4())

    scenario = Scenario(
        id=scenario_id,
        name=request.name,
        description=request.description,
        intervention_type=request.intervention_type.value,
        intervention_year=request.intervention_year,
        intervention_data={
            "description": request.intervention_description,
            "magnitude": request.magnitude,
            "affected_regions": request.affected_regions,
            "parameters": request.parameters,
        },
        status="running",
    )
    db.add(scenario)

    simulation = Simulation(
        id=simulation_id,
        scenario_id=scenario_id,
        status="running",
        start_year=request.start_year,
        end_year=request.end_year,
    )
    db.add(simulation)
    await db.commit()

    background_tasks.add_task(
        _run_simulation,
        simulation_id=simulation_id,
        scenario_id=scenario_id,
        request=request,
    )

    return SimulationResponse(
        simulation_id=simulation_id,
        scenario_id=scenario_id,
        status="running",
        message="Simulation started. Poll /api/v1/simulate/{simulation_id} for results.",
    )


@router.get("/{simulation_id}")
async def get_simulation(
    simulation_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Retrieve simulation results by ID."""
    from sqlalchemy import select

    result = await db.execute(
        select(Simulation).where(Simulation.id == simulation_id)
    )
    simulation = result.scalar_one_or_none()

    if not simulation:
        raise HTTPException(status_code=404, detail="Simulation not found")

    return {
        "simulation_id": simulation.id,
        "scenario_id": simulation.scenario_id,
        "status": simulation.status,
        "progress": simulation.progress,
        "confidence_score": simulation.confidence_score,
        "timeline_data": simulation.timeline_data,
        "error_message": simulation.error_message,
        "created_at": simulation.created_at.isoformat(),
        "completed_at": (
            simulation.completed_at.isoformat() if simulation.completed_at else None
        ),
    }


@router.post("/quick")
async def quick_simulate(request: SimulationRequest):
    """
    Synchronous simulation — runs immediately and returns full result.
    Best for small simulations (< 50 year span).
    """
    intervention = Intervention(
        type=request.intervention_type,
        year=request.intervention_year,
        description=request.intervention_description,
        magnitude=request.magnitude,
        affected_regions=request.affected_regions,
        parameters=request.parameters,
    )

    try:
        timeline = cre.simulate(
            intervention=intervention,
            start_year=request.start_year,
            end_year=request.end_year,
            scenario_id=str(uuid.uuid4()),
        )
        return cre.to_api_response(timeline)
    except Exception as e:
        logger.error("Simulation failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")


async def _run_simulation(
    simulation_id: str,
    scenario_id: str,
    request: SimulationRequest,
):
    """Background task: run simulation and store results."""
    from database.connection import AsyncSessionLocal
    from datetime import datetime

    async with AsyncSessionLocal() as db:
        try:
            intervention = Intervention(
                type=request.intervention_type,
                year=request.intervention_year,
                description=request.intervention_description,
                magnitude=request.magnitude,
                affected_regions=request.affected_regions,
                parameters=request.parameters,
            )

            timeline = cre.simulate(
                intervention=intervention,
                start_year=request.start_year,
                end_year=request.end_year,
                scenario_id=scenario_id,
            )
            result = cre.to_api_response(timeline)

            from sqlalchemy import select, update

            await db.execute(
                update(Simulation)
                .where(Simulation.id == simulation_id)
                .values(
                    status="completed",
                    progress=100,
                    timeline_data=result,
                    confidence_score=timeline.overall_confidence,
                    completed_at=datetime.utcnow(),
                )
            )
            await db.execute(
                update(Scenario)
                .where(Scenario.id == scenario_id)
                .values(status="completed")
            )
            await db.commit()
            logger.info("Simulation completed", simulation_id=simulation_id)

        except Exception as e:
            logger.error("Background simulation failed", error=str(e))
            from sqlalchemy import update

            await db.execute(
                update(Simulation)
                .where(Simulation.id == simulation_id)
                .values(status="failed", error_message=str(e))
            )
            await db.commit()
