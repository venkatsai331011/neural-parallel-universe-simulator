"""
Unit Tests — Backend Services
"""
import pytest
import math
from services.counterfactual_engine import (
    CounterfactualRealityEngine,
    Intervention,
    InterventionType,
    SocietalDimension,
    _interpolate_baseline,
    _temporal_decay,
)


class TestTemporalDecay:
    def test_zero_at_negative_time(self):
        assert _temporal_decay(1950, 1940) == 0.0

    def test_rises_after_intervention(self):
        t5 = _temporal_decay(1950, 1955)
        t20 = _temporal_decay(1950, 1970)
        assert t20 > t5  # Effect grows after intervention

    def test_bounded_between_zero_and_one(self):
        for dt in [0, 5, 10, 20, 50, 100]:
            val = _temporal_decay(1950, 1950 + dt)
            assert 0.0 <= val <= 1.0, f"Decay out of bounds at dt={dt}: {val}"

    def test_eventually_decays(self):
        t50 = _temporal_decay(1950, 2000)
        t200 = _temporal_decay(1950, 2150)
        assert t200 < t50  # Long-run decay


class TestBaselineInterpolation:
    def test_economy_1900(self):
        val = _interpolate_baseline(SocietalDimension.ECONOMY, 1900)
        assert 5.0 <= val <= 12.0

    def test_technology_2020(self):
        val = _interpolate_baseline(SocietalDimension.TECHNOLOGY, 2020)
        assert 80.0 <= val <= 95.0

    def test_monotone_economy(self):
        """Economy should be roughly increasing over time."""
        vals = [_interpolate_baseline(SocietalDimension.ECONOMY, y) for y in range(1900, 2021, 20)]
        assert all(vals[i] <= vals[i + 1] * 1.2 for i in range(len(vals) - 1))

    def test_environment_declining(self):
        """Environment should be declining (degrading)."""
        v1950 = _interpolate_baseline(SocietalDimension.ENVIRONMENT, 1950)
        v2020 = _interpolate_baseline(SocietalDimension.ENVIRONMENT, 2020)
        assert v2020 < v1950


class TestCounterfactualRealityEngine:
    @pytest.fixture
    def engine(self):
        return CounterfactualRealityEngine(seed=42)

    @pytest.fixture
    def tech_intervention(self):
        return Intervention(
            type=InterventionType.TECHNOLOGY,
            year=1950,
            description="The internet was invented in 1950",
            magnitude=0.9,
        )

    def test_simulate_returns_timeline(self, engine, tech_intervention):
        result = engine.simulate(
            intervention=tech_intervention,
            start_year=1900,
            end_year=2050,
            scenario_id="test-001",
        )
        assert result is not None
        assert result.scenario_id == "test-001"

    def test_timeline_has_events(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-002")
        assert len(result.events) >= 1
        # Must have at least the divergence point
        divergences = [e for e in result.events if e.is_divergence_point]
        assert len(divergences) == 1

    def test_divergence_event_at_correct_year(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-003")
        div_events = [e for e in result.events if e.is_divergence_point]
        assert div_events[0].year == 1950

    def test_all_dimensions_in_trajectories(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-004")
        expected_dims = {"economy", "technology", "education", "population", "politics", "environment"}
        assert set(result.dimension_trajectories.keys()) == expected_dims

    def test_trajectory_length(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-005")
        for dim, states in result.dimension_trajectories.items():
            assert len(states) == (2050 - 1900 + 1), f"Wrong length for {dim}"

    def test_confidence_between_zero_and_one(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-006")
        assert 0.0 <= result.overall_confidence <= 1.0

    def test_divergence_score_between_zero_and_one(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-007")
        assert 0.0 <= result.divergence_score <= 1.0

    def test_negative_magnitude_suppresses_technology(self, engine):
        intervention = Intervention(
            type=InterventionType.TECHNOLOGY,
            year=2000,
            description="No smartphones invented",
            magnitude=-0.85,
        )
        result = engine.simulate(intervention, 1980, 2050, "test-008")
        tech_states = result.dimension_trajectories["technology"]
        # Find state in 2040 - technology should be lower than baseline
        state_2040 = next((s for s in tech_states if s["year"] == 2040), None)
        assert state_2040 is not None
        assert state_2040["delta_percent"] < 0

    def test_conflict_reduces_economy(self, engine):
        intervention = Intervention(
            type=InterventionType.CONFLICT,
            year=1939,
            description="World War II",
            magnitude=-1.0,
        )
        result = engine.simulate(intervention, 1900, 2050, "test-009")
        econ_states = result.dimension_trajectories["economy"]
        # Economy should be negative delta in years right after conflict
        state_1960 = next((s for s in econ_states if s["year"] == 1960), None)
        assert state_1960 is not None
        assert state_1960["delta_percent"] < 0

    def test_api_response_serializable(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-010")
        response = engine.to_api_response(result)
        import json
        serialized = json.dumps(response)
        assert len(serialized) > 100

    def test_key_differences_list(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-011")
        assert isinstance(result.key_differences, list)

    def test_causal_explanation_not_empty(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-012")
        assert len(result.causal_explanation) > 50

    def test_summary_mentions_intervention(self, engine, tech_intervention):
        result = engine.simulate(tech_intervention, 1900, 2050, "test-013")
        assert "internet" in result.summary.lower() or "1950" in result.summary

    @pytest.mark.parametrize("intervention_type", list(InterventionType))
    def test_all_intervention_types(self, engine, intervention_type):
        intervention = Intervention(
            type=intervention_type,
            year=1970,
            description=f"Test {intervention_type.value} intervention",
            magnitude=0.5,
        )
        result = engine.simulate(intervention, 1950, 2050, f"test-{intervention_type.value}")
        assert result is not None
        assert len(result.dimension_trajectories) == 6
