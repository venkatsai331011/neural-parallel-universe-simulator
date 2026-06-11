/**
 * API client for the Neural Parallel Universe Simulator backend.
 */
const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type InterventionType =
  | "technology"
  | "population"
  | "economic"
  | "political"
  | "scientific"
  | "conflict"
  | "environmental"
  | "social";

export interface SimulationRequest {
  name: string;
  description?: string;
  intervention_type: InterventionType;
  intervention_year: number;
  intervention_description: string;
  magnitude: number;
  affected_regions?: string[];
  start_year?: number;
  end_year?: number;
  parameters?: Record<string, unknown>;
}

export interface DimensionState {
  year: number;
  baseline: number;
  counterfactual: number;
  delta_percent: number;
  confidence: number;
  key_drivers: string[];
}

export interface TimelineEvent {
  year: number;
  title: string;
  description: string;
  event_type: string;
  probability: number;
  impact_score: number;
  dimensions_affected: Record<string, number>;
  causal_chain: string[];
  is_divergence_point: boolean;
}

export interface SimulationResult {
  scenario_id: string;
  intervention: {
    type: InterventionType;
    year: number;
    description: string;
    magnitude: number;
    affected_regions: string[];
  };
  baseline_year: number;
  end_year: number;
  overall_confidence: number;
  divergence_score: number;
  summary: string;
  key_differences: string[];
  causal_explanation: string;
  events: TimelineEvent[];
  dimension_trajectories: Record<string, DimensionState[]>;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
  intervention_type: InterventionType;
  intervention_year: number;
  magnitude: number;
  tags: string[];
}

export interface HistoricalEvent {
  year: number;
  title: string;
  type: string;
  impact: number;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  simulate: {
    quick: (req: SimulationRequest) =>
      post<SimulationResult>("/api/v1/simulate/quick", req),

    create: (req: SimulationRequest) =>
      post<{ simulation_id: string; scenario_id: string; status: string }>(
        "/api/v1/simulate/",
        req
      ),

    get: (id: string) =>
      get<{
        simulation_id: string;
        status: string;
        progress: number;
        timeline_data: SimulationResult | null;
      }>(`/api/v1/simulate/${id}`),
  },

  timeline: {
    presets: () => get<{ presets: Preset[]; total: number }>("/api/v1/timeline/presets"),
    preset: (id: string) => get<Preset>(`/api/v1/timeline/presets/${id}`),
  },

  history: {
    events: (params?: { year_from?: number; year_to?: number; event_type?: string }) => {
      const qs = new URLSearchParams();
      if (params?.year_from) qs.set("year_from", String(params.year_from));
      if (params?.year_to) qs.set("year_to", String(params.year_to));
      if (params?.event_type) qs.set("event_type", params.event_type);
      return get<{ events: HistoricalEvent[] }>(`/api/v1/history/events?${qs}`);
    },

    indicators: (country = "WORLD", indicator = "GDP") =>
      get<{ data: { year: number; value: number }[] }>(
        `/api/v1/history/indicators?country=${country}&indicator=${indicator}`
      ),
  },

  metrics: () => get<Record<string, unknown>>("/api/v1/metrics/"),

  health: () => get<{ status: string; version: string }>("/health/"),
};
