"""SQLAlchemy database models."""
from datetime import datetime
from typing import Optional, Dict, Any
from sqlalchemy import (
    String, Integer, Float, Boolean, DateTime, Text, JSON,
    ForeignKey, Index
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func
import uuid

from database.connection import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


class Scenario(Base):
    __tablename__ = "scenarios"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    intervention_type: Mapped[str] = mapped_column(String(100), nullable=False)
    intervention_year: Mapped[int] = mapped_column(Integer, nullable=False)
    intervention_data: Mapped[Dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(50), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    simulations: Mapped[list["Simulation"]] = relationship(
        back_populates="scenario", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_scenarios_intervention_type", "intervention_type"),
        Index("ix_scenarios_created_at", "created_at"),
    )


class Simulation(Base):
    __tablename__ = "simulations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    scenario_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("scenarios.id"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(50), default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    start_year: Mapped[int] = mapped_column(Integer, default=1900)
    end_year: Mapped[int] = mapped_column(Integer, default=2050)
    timeline_data: Mapped[Optional[Dict]] = mapped_column(JSON)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float)
    model_versions: Mapped[Dict] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    scenario: Mapped["Scenario"] = relationship(back_populates="simulations")
    timeline_events: Mapped[list["TimelineEvent"]] = relationship(
        back_populates="simulation", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_simulations_scenario_id", "scenario_id"),
        Index("ix_simulations_status", "status"),
    )


class TimelineEvent(Base):
    __tablename__ = "timeline_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    simulation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("simulations.id"), nullable=False
    )
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    probability: Mapped[float] = mapped_column(Float, default=1.0)
    impact_score: Mapped[float] = mapped_column(Float, default=0.0)
    dimensions_affected: Mapped[Dict] = mapped_column(JSON, default=dict)
    causal_chain: Mapped[Dict] = mapped_column(JSON, default=dict)
    is_divergence_point: Mapped[bool] = mapped_column(Boolean, default=False)

    simulation: Mapped["Simulation"] = relationship(back_populates="timeline_events")

    __table_args__ = (
        Index("ix_timeline_events_simulation_id", "simulation_id"),
        Index("ix_timeline_events_year", "year"),
    )


class HistoricalEvent(Base):
    __tablename__ = "historical_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    region: Mapped[Optional[str]] = mapped_column(String(100))
    country: Mapped[Optional[str]] = mapped_column(String(100))
    impact_score: Mapped[float] = mapped_column(Float, default=0.0)
    categories: Mapped[Dict] = mapped_column(JSON, default=list)
    metadata: Mapped[Dict] = mapped_column(JSON, default=dict)
    source: Mapped[Optional[str]] = mapped_column(String(255))

    __table_args__ = (
        Index("ix_historical_events_year", "year"),
        Index("ix_historical_events_type", "event_type"),
    )


class EconomicIndicator(Base):
    __tablename__ = "economic_indicators"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    country_code: Mapped[str] = mapped_column(String(10), nullable=False)
    indicator_code: Mapped[str] = mapped_column(String(100), nullable=False)
    indicator_name: Mapped[str] = mapped_column(String(255), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    value: Mapped[Optional[float]] = mapped_column(Float)
    unit: Mapped[Optional[str]] = mapped_column(String(50))
    source: Mapped[str] = mapped_column(String(50), default="world_bank")

    __table_args__ = (
        Index("ix_econ_country_indicator_year", "country_code", "indicator_code", "year"),
    )


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    simulation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("simulations.id")
    )
    input_hash: Mapped[Optional[str]] = mapped_column(String(64))
    output_summary: Mapped[Dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
