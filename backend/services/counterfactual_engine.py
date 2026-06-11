"""
Counterfactual Reality Engine (CRE)
====================================
The core novel component of the Neural Parallel Universe Simulator.

Architecture:
  1. Intervention Parser — normalizes the hypothetical change
  2. Causal Graph Lookup — identifies affected nodes in the world graph
  3. Propagation Engine — propagates effects through 6 societal dimensions
  4. Timeline Generator — synthesizes a coherent alternative timeline
  5. Confidence Estimator — quantifies uncertainty at each step
  6. Explainer — generates human-readable reasoning chains
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class InterventionType(str, Enum):
    TECHNOLOGY = "technology"
    POPULATION = "population"
    ECONOMIC = "economic"
    POLITICAL = "political"
    SCIENTIFIC = "scientific"
    ENVIRONMENTAL = "environmental"
    SOCIAL = "social"
    CONFLICT = "conflict"


class SocietalDimension(str, Enum):
    ECONOMY = "economy"
    POPULATION = "population"
    TECHNOLOGY = "technology"
    EDUCATION = "education"
    POLITICS = "politics"
    ENVIRONMENT = "environment"


@dataclass
class Intervention:
    """Represents a hypothetical change to the timeline."""
    type: InterventionType
    year: int
    description: str
    magnitude: float  # -1.0 to +1.0 normalized scale
    affected_regions: List[str] = field(default_factory=lambda: ["global"])
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DimensionState:
    """State of one societal dimension at a point in time."""
    dimension: SocietalDimension
    year: int
    baseline_value: float
    counterfactual_value: float
    delta_percent: float
    confidence: float
    key_drivers: List[str] = field(default_factory=list)

    @property
    def divergence(self) -> float:
        return abs(self.counterfactual_value - self.baseline_value)


@dataclass
class TimelineEvent:
    """A single event in the generated alternative timeline."""
    year: int
    title: str
    description: str
    event_type: str
    probability: float
    impact_score: float
    dimensions_affected: Dict[str, float]
    causal_chain: List[str]
    is_divergence_point: bool = False


@dataclass
class AlternativeTimeline:
    """A fully generated alternative timeline."""
    scenario_id: str
    intervention: Intervention
    baseline_year: int
    end_year: int
    events: List[TimelineEvent]
    dimension_trajectories: Dict[str, List[DimensionState]]
    overall_confidence: float
    divergence_score: float
    summary: str
    key_differences: List[str]
    causal_explanation: str


# ─────────────────────────────────────────────────────────────────────────────
# Causal Dependency Graph
# Encodes how each intervention type propagates across dimensions.
# Weights represent causal strength; negative = inhibiting effect.
# ─────────────────────────────────────────────────────────────────────────────
CAUSAL_DEPENDENCY_GRAPH: Dict[InterventionType, Dict[SocietalDimension, float]] = {
    InterventionType.TECHNOLOGY: {
        SocietalDimension.ECONOMY: 0.85,
        SocietalDimension.EDUCATION: 0.70,
        SocietalDimension.POLITICS: 0.45,
        SocietalDimension.POPULATION: 0.30,
        SocietalDimension.ENVIRONMENT: -0.40,
        SocietalDimension.TECHNOLOGY: 1.00,
    },
    InterventionType.POPULATION: {
        SocietalDimension.ECONOMY: 0.60,
        SocietalDimension.EDUCATION: -0.35,
        SocietalDimension.POLITICS: 0.55,
        SocietalDimension.POPULATION: 1.00,
        SocietalDimension.ENVIRONMENT: -0.65,
        SocietalDimension.TECHNOLOGY: 0.25,
    },
    InterventionType.ECONOMIC: {
        SocietalDimension.ECONOMY: 1.00,
        SocietalDimension.EDUCATION: 0.55,
        SocietalDimension.POLITICS: 0.70,
        SocietalDimension.POPULATION: 0.40,
        SocietalDimension.ENVIRONMENT: -0.30,
        SocietalDimension.TECHNOLOGY: 0.50,
    },
    InterventionType.POLITICAL: {
        SocietalDimension.ECONOMY: 0.65,
        SocietalDimension.EDUCATION: 0.50,
        SocietalDimension.POLITICS: 1.00,
        SocietalDimension.POPULATION: 0.25,
        SocietalDimension.ENVIRONMENT: 0.35,
        SocietalDimension.TECHNOLOGY: 0.30,
    },
    InterventionType.SCIENTIFIC: {
        SocietalDimension.ECONOMY: 0.60,
        SocietalDimension.EDUCATION: 0.90,
        SocietalDimension.POLITICS: 0.30,
        SocietalDimension.POPULATION: 0.45,
        SocietalDimension.ENVIRONMENT: 0.50,
        SocietalDimension.TECHNOLOGY: 0.95,
    },
    InterventionType.ENVIRONMENTAL: {
        SocietalDimension.ECONOMY: -0.50,
        SocietalDimension.EDUCATION: 0.20,
        SocietalDimension.POLITICS: 0.60,
        SocietalDimension.POPULATION: -0.40,
        SocietalDimension.ENVIRONMENT: 1.00,
        SocietalDimension.TECHNOLOGY: 0.30,
    },
    InterventionType.CONFLICT: {
        SocietalDimension.ECONOMY: -0.75,
        SocietalDimension.EDUCATION: -0.60,
        SocietalDimension.POLITICS: 0.85,
        SocietalDimension.POPULATION: -0.80,
        SocietalDimension.ENVIRONMENT: -0.55,
        SocietalDimension.TECHNOLOGY: -0.20,
    },
    InterventionType.SOCIAL: {
        SocietalDimension.ECONOMY: 0.45,
        SocietalDimension.EDUCATION: 0.75,
        SocietalDimension.POLITICS: 0.65,
        SocietalDimension.POPULATION: 0.50,
        SocietalDimension.ENVIRONMENT: 0.30,
        SocietalDimension.TECHNOLOGY: 0.40,
    },
}

# Baseline trajectories: approximate real-world values (normalized 0–100)
BASELINE_TRAJECTORIES: Dict[SocietalDimension, Dict] = {
    SocietalDimension.ECONOMY: {
        "1900": 8.0, "1950": 18.0, "1970": 32.0, "1990": 50.0,
        "2000": 62.0, "2010": 74.0, "2020": 82.0, "2024": 87.0,
        "growth_rate": 0.025,
    },
    SocietalDimension.TECHNOLOGY: {
        "1900": 3.0, "1950": 10.0, "1970": 20.0, "1990": 38.0,
        "2000": 55.0, "2010": 72.0, "2020": 88.0, "2024": 94.0,
        "growth_rate": 0.045,
    },
    SocietalDimension.EDUCATION: {
        "1900": 12.0, "1950": 28.0, "1970": 42.0, "1990": 58.0,
        "2000": 67.0, "2010": 74.0, "2020": 80.0, "2024": 83.0,
        "growth_rate": 0.018,
    },
    SocietalDimension.POPULATION: {
        "1900": 16.0, "1950": 25.0, "1970": 36.0, "1990": 53.0,
        "2000": 62.0, "2010": 70.0, "2020": 78.0, "2024": 81.0,
        "growth_rate": 0.012,
    },
    SocietalDimension.POLITICS: {
        "1900": 15.0, "1950": 25.0, "1970": 38.0, "1990": 55.0,
        "2000": 62.0, "2010": 68.0, "2020": 65.0, "2024": 64.0,
        "growth_rate": 0.010,
    },
    SocietalDimension.ENVIRONMENT: {
        "1900": 85.0, "1950": 76.0, "1970": 62.0, "1990": 50.0,
        "2000": 44.0, "2010": 38.0, "2020": 33.0, "2024": 31.0,
        "growth_rate": -0.012,
    },
}


def _interpolate_baseline(dimension: SocietalDimension, year: int) -> float:
    """Interpolate baseline value for a dimension at a given year."""
    traj = BASELINE_TRAJECTORIES[dimension]
    years = sorted([int(k) for k in traj.keys() if k.isdigit()])
    values = [traj[str(y)] for y in years]

    if year <= years[0]:
        return values[0]
    if year >= years[-1]:
        # Extrapolate with growth rate
        base = values[-1]
        dt = year - years[-1]
        rate = traj.get("growth_rate", 0.01)
        return min(100.0, max(0.0, base * (1 + rate) ** dt))

    for i in range(len(years) - 1):
        if years[i] <= year <= years[i + 1]:
            t = (year - years[i]) / (years[i + 1] - years[i])
            return values[i] + t * (values[i + 1] - values[i])

    return 50.0


def _temporal_decay(year_of_intervention: int, current_year: int) -> float:
    """Effect magnitude decays over time with S-curve adaptation."""
    dt = current_year - year_of_intervention
    if dt < 0:
        return 0.0
    # Fast rise, plateau, then slow decay
    rise = 1 - math.exp(-dt / 8)
    decay = math.exp(-dt / 80)
    return rise * decay * 0.9 + 0.1 * (1 if dt > 5 else 0)


def _second_order_effects(
    primary_effects: Dict[SocietalDimension, float]
) -> Dict[SocietalDimension, float]:
    """Compute second-order cross-dimension interactions."""
    second_order: Dict[SocietalDimension, float] = {d: 0.0 for d in SocietalDimension}

    interaction_matrix = {
        (SocietalDimension.ECONOMY, SocietalDimension.EDUCATION): 0.40,
        (SocietalDimension.EDUCATION, SocietalDimension.TECHNOLOGY): 0.55,
        (SocietalDimension.TECHNOLOGY, SocietalDimension.ECONOMY): 0.60,
        (SocietalDimension.POLITICS, SocietalDimension.ECONOMY): 0.35,
        (SocietalDimension.POPULATION, SocietalDimension.ENVIRONMENT): -0.45,
        (SocietalDimension.ENVIRONMENT, SocietalDimension.ECONOMY): -0.30,
    }

    for (source, target), strength in interaction_matrix.items():
        if source in primary_effects:
            second_order[target] += primary_effects[source] * strength * 0.3

    return second_order


class CounterfactualRealityEngine:
    """
    Core engine that generates alternative timelines from hypothetical interventions.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        logger.info("CounterfactualRealityEngine initialized")

    def simulate(
        self,
        intervention: Intervention,
        start_year: int,
        end_year: int,
        scenario_id: str,
    ) -> AlternativeTimeline:
        """
        Main entry point: run a full counterfactual simulation.

        Args:
            intervention: The hypothetical change to apply
            start_year: Year to begin the timeline from
            end_year: Year to end the timeline at
            scenario_id: Unique identifier for this run

        Returns:
            AlternativeTimeline with full trajectory and events
        """
        logger.info(
            "Starting CRE simulation",
            scenario_id=scenario_id,
            intervention_type=intervention.type,
            intervention_year=intervention.year,
        )

        # Step 1: Compute dimension trajectories
        trajectories = self._compute_trajectories(intervention, start_year, end_year)

        # Step 2: Generate timeline events
        events = self._generate_events(intervention, trajectories, start_year, end_year)

        # Step 3: Calculate confidence
        confidence = self._estimate_confidence(intervention, end_year)

        # Step 4: Calculate divergence score
        divergence = self._calculate_divergence(trajectories)

        # Step 5: Generate summary
        summary = self._generate_summary(intervention, trajectories, events)
        key_diffs = self._extract_key_differences(trajectories, events)
        explanation = self._build_causal_explanation(intervention, trajectories)

        return AlternativeTimeline(
            scenario_id=scenario_id,
            intervention=intervention,
            baseline_year=start_year,
            end_year=end_year,
            events=events,
            dimension_trajectories={d.value: states for d, states in trajectories.items()},
            overall_confidence=confidence,
            divergence_score=divergence,
            summary=summary,
            key_differences=key_diffs,
            causal_explanation=explanation,
        )

    def _compute_trajectories(
        self,
        intervention: Intervention,
        start_year: int,
        end_year: int,
    ) -> Dict[SocietalDimension, List[DimensionState]]:
        """Propagate the intervention through all dimensions across years."""
        trajectories: Dict[SocietalDimension, List[DimensionState]] = {
            d: [] for d in SocietalDimension
        }

        causal_weights = CAUSAL_DEPENDENCY_GRAPH.get(intervention.type, {})

        for year in range(start_year, end_year + 1):
            temporal_factor = _temporal_decay(intervention.year, year)

            # Primary effects
            primary = {
                dim: intervention.magnitude * weight * temporal_factor
                for dim, weight in causal_weights.items()
            }

            # Second-order interactions
            secondary = _second_order_effects(primary)

            for dim in SocietalDimension:
                baseline = _interpolate_baseline(dim, year)
                effect = primary.get(dim, 0.0) + secondary.get(dim, 0.0)

                # Add stochastic noise (epistemic uncertainty)
                noise = self.np_rng.normal(0, 0.02 * abs(effect) + 0.5)
                counterfactual = max(0.0, min(100.0, baseline + effect * 20 + noise))

                delta_pct = (
                    ((counterfactual - baseline) / baseline * 100)
                    if baseline > 0 else 0.0
                )

                # Confidence decreases with distance from intervention and magnitude
                base_confidence = 0.95
                year_penalty = 0.003 * max(0, year - intervention.year)
                magnitude_penalty = 0.05 * (1 - abs(intervention.magnitude))
                confidence = max(0.20, base_confidence - year_penalty - magnitude_penalty)

                # Determine key drivers
                drivers = self._identify_drivers(dim, intervention, effect)

                trajectories[dim].append(
                    DimensionState(
                        dimension=dim,
                        year=year,
                        baseline_value=round(baseline, 2),
                        counterfactual_value=round(counterfactual, 2),
                        delta_percent=round(delta_pct, 2),
                        confidence=round(confidence, 3),
                        key_drivers=drivers,
                    )
                )

        return trajectories

    def _identify_drivers(
        self,
        dimension: SocietalDimension,
        intervention: Intervention,
        effect: float,
    ) -> List[str]:
        """Identify the primary causal drivers for a dimension change."""
        drivers = []
        if abs(effect) < 0.01:
            return ["No significant direct effect"]

        direction = "increase" if effect > 0 else "decrease"

        driver_templates = {
            SocietalDimension.ECONOMY: [
                f"Productivity {direction} from {intervention.type} change",
                f"Trade pattern shift",
                f"Labor market adaptation",
            ],
            SocietalDimension.TECHNOLOGY: [
                f"R&D investment {direction}",
                f"Knowledge diffusion rate change",
                f"Innovation ecosystem shift",
            ],
            SocietalDimension.EDUCATION: [
                f"Literacy rate {direction}",
                f"Access to information {direction}",
                f"Educational institution adaptation",
            ],
            SocietalDimension.POPULATION: [
                f"Life expectancy shift",
                f"Birth rate adjustment",
                f"Migration pattern change",
            ],
            SocietalDimension.POLITICS: [
                f"Power structure {direction}",
                f"Democratic index shift",
                f"Geopolitical realignment",
            ],
            SocietalDimension.ENVIRONMENT: [
                f"Resource consumption {direction}",
                f"Industrial footprint change",
                f"Ecosystem pressure shift",
            ],
        }

        templates = driver_templates.get(dimension, ["Indirect effect"])
        return templates[:2]

    def _generate_events(
        self,
        intervention: Intervention,
        trajectories: Dict[SocietalDimension, List[DimensionState]],
        start_year: int,
        end_year: int,
    ) -> List[TimelineEvent]:
        """Generate plausible timeline events based on dimension trajectories."""
        events: List[TimelineEvent] = []

        # Divergence point at intervention
        events.append(
            TimelineEvent(
                year=intervention.year,
                title=f"Intervention: {intervention.description}",
                description=(
                    f"In this alternative timeline, {intervention.description.lower()} "
                    f"at the magnitude of {intervention.magnitude:+.1f} standard deviations "
                    f"from the historical baseline."
                ),
                event_type="divergence_point",
                probability=1.0,
                impact_score=abs(intervention.magnitude),
                dimensions_affected={
                    dim.value: CAUSAL_DEPENDENCY_GRAPH.get(intervention.type, {}).get(dim, 0.0)
                    for dim in SocietalDimension
                },
                causal_chain=[intervention.description],
                is_divergence_point=True,
            )
        )

        # Generate events every ~10 years based on trajectory shifts
        event_years = list(range(
            max(start_year, intervention.year),
            end_year + 1,
            10
        ))

        for year in event_years:
            year_idx = year - start_year
            if year_idx < 0:
                continue

            # Find the most changed dimension this decade
            max_delta = 0.0
            dominant_dim: Optional[SocietalDimension] = None
            for dim, states in trajectories.items():
                if year_idx < len(states):
                    delta = abs(states[year_idx].delta_percent)
                    if delta > max_delta:
                        max_delta = delta
                        dominant_dim = dim

            if dominant_dim is None or max_delta < 2.0:
                continue

            state = trajectories[dominant_dim][year_idx]
            direction = "rises" if state.delta_percent > 0 else "falls"
            event = self._synthesize_event(
                year, dominant_dim, state, direction, intervention, max_delta
            )
            if event:
                events.append(event)

        return sorted(events, key=lambda e: e.year)

    def _synthesize_event(
        self,
        year: int,
        dimension: SocietalDimension,
        state: DimensionState,
        direction: str,
        intervention: Intervention,
        delta_magnitude: float,
    ) -> Optional[TimelineEvent]:
        """Synthesize a plausible narrative event from a dimension shift."""
        event_templates: Dict[SocietalDimension, List[Dict]] = {
            SocietalDimension.TECHNOLOGY: [
                {
                    "title": "Accelerated Technological Revolution",
                    "desc": "Rapid adoption of {tech} reshapes industrial production and daily life.",
                    "tech": "new computational systems",
                },
                {
                    "title": "Global Technology Diffusion Wave",
                    "desc": "Technological innovations spread faster across regions, reducing inequality.",
                    "tech": "communication networks",
                },
            ],
            SocietalDimension.ECONOMY: [
                {
                    "title": "Economic Restructuring Period",
                    "desc": "Global GDP trajectory diverges significantly from baseline projection.",
                    "tech": "",
                },
                {
                    "title": "New Trade Network Formation",
                    "desc": "Alternative economic alliances emerge in response to changed conditions.",
                    "tech": "",
                },
            ],
            SocietalDimension.POPULATION: [
                {
                    "title": "Demographic Transition Shift",
                    "desc": "Population growth patterns differ markedly from baseline, affecting resources.",
                    "tech": "",
                },
            ],
            SocietalDimension.EDUCATION: [
                {
                    "title": "Educational Access Expansion",
                    "desc": "Literacy and educational attainment reach new milestones ahead of schedule.",
                    "tech": "",
                },
            ],
            SocietalDimension.POLITICS: [
                {
                    "title": "Geopolitical Realignment",
                    "desc": "Political power structures shift in response to changed economic realities.",
                    "tech": "",
                },
            ],
            SocietalDimension.ENVIRONMENT: [
                {
                    "title": "Environmental Trajectory Change",
                    "desc": "Ecological systems follow a different path due to altered human activity.",
                    "tech": "",
                },
            ],
        }

        templates = event_templates.get(dimension, [])
        if not templates:
            return None

        template = self.rng.choice(templates)
        prob = max(0.3, state.confidence)
        impact = min(1.0, abs(delta_magnitude) / 50.0)

        return TimelineEvent(
            year=year,
            title=template["title"],
            description=template["desc"].format(tech=template.get("tech", "")),
            event_type=dimension.value,
            probability=round(prob, 3),
            impact_score=round(impact, 3),
            dimensions_affected={dimension.value: state.delta_percent / 100.0},
            causal_chain=[
                intervention.description,
                f"{dimension.value} {direction} by {abs(delta_magnitude):.1f}%",
                template["title"],
            ],
            is_divergence_point=False,
        )

    def _estimate_confidence(
        self, intervention: Intervention, end_year: int
    ) -> float:
        """Overall confidence score for the simulation."""
        years_ahead = max(0, end_year - intervention.year)
        # Confidence decreases with time and with extreme magnitudes
        time_factor = math.exp(-years_ahead / 120)
        magnitude_factor = 1 - 0.3 * abs(abs(intervention.magnitude) - 0.5)
        return round(max(0.15, min(0.95, time_factor * magnitude_factor * 0.90)), 3)

    def _calculate_divergence(
        self, trajectories: Dict[SocietalDimension, List[DimensionState]]
    ) -> float:
        """Calculate overall divergence from baseline (0–1 scale)."""
        total_delta = 0.0
        count = 0
        for states in trajectories.values():
            for state in states[-10:]:  # Last 10 years
                total_delta += abs(state.delta_percent)
                count += 1
        return round(min(1.0, (total_delta / count) / 100.0) if count > 0 else 0.0, 4)

    def _generate_summary(
        self,
        intervention: Intervention,
        trajectories: Dict[SocietalDimension, List[DimensionState]],
        events: List[TimelineEvent],
    ) -> str:
        """Generate a concise natural-language summary of the simulation."""
        end_states = {
            dim: states[-1] for dim, states in trajectories.items() if states
        }

        most_impacted = max(end_states.values(), key=lambda s: abs(s.delta_percent))
        divergence_events = [e for e in events if e.is_divergence_point]

        return (
            f"In this alternative timeline, {intervention.description} "
            f"triggers a cascade of changes primarily affecting "
            f"{most_impacted.dimension.value} "
            f"({most_impacted.delta_percent:+.1f}% from baseline by {most_impacted.year}). "
            f"The simulation generated {len(events)} significant timeline events "
            f"across {len(divergence_events)} major divergence points."
        )

    def _extract_key_differences(
        self,
        trajectories: Dict[SocietalDimension, List[DimensionState]],
        events: List[TimelineEvent],
    ) -> List[str]:
        """Extract the most notable differences from the baseline timeline."""
        diffs = []

        for dim, states in trajectories.items():
            if not states:
                continue
            end_state = states[-1]
            if abs(end_state.delta_percent) > 10:
                direction = "higher" if end_state.delta_percent > 0 else "lower"
                diffs.append(
                    f"{dim.value.capitalize()} index is {abs(end_state.delta_percent):.1f}% "
                    f"{direction} than baseline by {end_state.year}"
                )

        # Add top events
        top_events = sorted(events, key=lambda e: e.impact_score, reverse=True)[:3]
        for event in top_events:
            if not event.is_divergence_point:
                diffs.append(f"Key event ({event.year}): {event.title}")

        return diffs[:8]

    def _build_causal_explanation(
        self,
        intervention: Intervention,
        trajectories: Dict[SocietalDimension, List[DimensionState]],
    ) -> str:
        """Build a detailed causal reasoning explanation."""
        weights = CAUSAL_DEPENDENCY_GRAPH.get(intervention.type, {})
        top_effects = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)[:3]

        lines = [
            f"**Causal Chain Analysis**",
            f"",
            f"The intervention '{intervention.description}' operates through the "
            f"{intervention.type.value} channel with magnitude {intervention.magnitude:+.2f}.",
            f"",
            f"**Primary causal pathways:**",
        ]

        for dim, weight in top_effects:
            direction = "amplifies" if weight > 0 else "suppresses"
            lines.append(
                f"- {intervention.type.value.capitalize()} change {direction} "
                f"{dim.value} development (causal weight: {weight:+.2f})"
            )

        lines += [
            f"",
            f"**Temporal dynamics:**",
            f"Effects peak approximately 15–25 years after the intervention and then "
            f"gradually diffuse as societies adapt. Second-order feedback loops between "
            f"technology, education, and economy create non-linear amplification effects.",
            f"",
            f"**Confidence factors:**",
            f"Uncertainty grows with temporal distance from the intervention point. "
            f"Historical analogues suggest interventions of this magnitude have produced "
            f"measurable societal divergence within 20–30 years.",
        ]

        return "\n".join(lines)

    def to_api_response(self, timeline: AlternativeTimeline) -> Dict[str, Any]:
        """Serialize a timeline to a JSON-safe API response dict."""
        return {
            "scenario_id": timeline.scenario_id,
            "intervention": {
                "type": timeline.intervention.type,
                "year": timeline.intervention.year,
                "description": timeline.intervention.description,
                "magnitude": timeline.intervention.magnitude,
                "affected_regions": timeline.intervention.affected_regions,
            },
            "baseline_year": timeline.baseline_year,
            "end_year": timeline.end_year,
            "overall_confidence": timeline.overall_confidence,
            "divergence_score": timeline.divergence_score,
            "summary": timeline.summary,
            "key_differences": timeline.key_differences,
            "causal_explanation": timeline.causal_explanation,
            "events": [
                {
                    "year": e.year,
                    "title": e.title,
                    "description": e.description,
                    "event_type": e.event_type,
                    "probability": e.probability,
                    "impact_score": e.impact_score,
                    "dimensions_affected": e.dimensions_affected,
                    "causal_chain": e.causal_chain,
                    "is_divergence_point": e.is_divergence_point,
                }
                for e in timeline.events
            ],
            "dimension_trajectories": {
                dim_name: [
                    {
                        "year": s.year,
                        "baseline": s.baseline_value,
                        "counterfactual": s.counterfactual_value,
                        "delta_percent": s.delta_percent,
                        "confidence": s.confidence,
                        "key_drivers": s.key_drivers,
                    }
                    for s in states
                ]
                for dim_name, states in timeline.dimension_trajectories.items()
            },
        }
