# API Reference

Base URL: `https://neural-parallel-universe-api.render.com`
All endpoints return JSON. No authentication required for public endpoints.

---

## POST /api/v1/simulate/quick

Run a synchronous counterfactual simulation.

**Request Body:**
```json
{
  "name": "Internet in 1950",
  "description": "Optional scenario description",
  "intervention_type": "technology",
  "intervention_year": 1950,
  "intervention_description": "The internet was invented in 1950",
  "magnitude": 0.85,
  "affected_regions": ["global"],
  "start_year": 1900,
  "end_year": 2050,
  "parameters": {}
}
```

**Intervention Types:** `technology | population | economic | political | scientific | conflict | environmental | social`

**Magnitude:** Float in [-1.0, +1.0]. Positive = amplifying, Negative = suppressing/removing.

**Response:**
```json
{
  "scenario_id": "uuid",
  "intervention": { "type": "technology", "year": 1950, "description": "...", "magnitude": 0.85 },
  "baseline_year": 1900,
  "end_year": 2050,
  "overall_confidence": 0.72,
  "divergence_score": 0.18,
  "summary": "In this alternative timeline...",
  "key_differences": ["Technology index is 22.4% higher by 2050", "..."],
  "causal_explanation": "**Causal Chain Analysis**\n...",
  "events": [
    {
      "year": 1950,
      "title": "Divergence Point: ...",
      "description": "...",
      "event_type": "divergence_point",
      "probability": 1.0,
      "impact_score": 0.85,
      "dimensions_affected": {"economy": 0.85, "technology": 1.0, ...},
      "causal_chain": ["..."],
      "is_divergence_point": true
    }
  ],
  "dimension_trajectories": {
    "economy": [
      {
        "year": 1900,
        "baseline": 8.0,
        "counterfactual": 8.0,
        "delta_percent": 0.0,
        "confidence": 0.95,
        "key_drivers": ["..."]
      }
    ]
  }
}
```

---

## POST /api/v1/simulate/

Create an async simulation job. Returns immediately; poll for results.

**Response:**
```json
{
  "simulation_id": "uuid",
  "scenario_id": "uuid",
  "status": "running",
  "message": "Simulation started. Poll /api/v1/simulate/{simulation_id} for results."
}
```

---

## GET /api/v1/simulate/{simulation_id}

Poll simulation status and retrieve results.

**Response:**
```json
{
  "simulation_id": "uuid",
  "scenario_id": "uuid",
  "status": "completed | running | failed",
  "progress": 100,
  "confidence_score": 0.72,
  "timeline_data": { ... },
  "error_message": null,
  "created_at": "2024-01-01T00:00:00",
  "completed_at": "2024-01-01T00:00:01"
}
```

---

## GET /api/v1/timeline/presets

List preset counterfactual scenarios.

**Response:**
```json
{
  "presets": [
    {
      "id": "internet-1950",
      "name": "Internet Invented in 1950",
      "description": "...",
      "intervention_type": "technology",
      "intervention_year": 1950,
      "magnitude": 0.9,
      "tags": ["technology", "communication", "economy"]
    }
  ],
  "total": 6
}
```

---

## GET /api/v1/history/events

Retrieve historical events with optional filters.

**Query Parameters:**
- `year_from` (int, optional): Start year
- `year_to` (int, optional): End year
- `event_type` (str, optional): Filter by type
- `limit` (int, default 50): Max results

---

## GET /api/v1/history/indicators

Retrieve economic indicator time series.

**Query Parameters:**
- `country` (str, default "WORLD"): Country code
- `indicator` (str, default "GDP"): Indicator name
- `year_from` (int): Start year
- `year_to` (int): End year

---

## POST /api/v1/explain/

Get a detailed causal explanation for a simulation.

**Request:**
```json
{ "simulation_id": "uuid", "dimension": "economy", "year": 2050 }
```

---

## GET /api/v1/metrics/

System metrics and model performance statistics.

---

## GET /health/

Health check. Returns `{"status": "ok", "version": "1.0.0"}`.

---

## Error Responses

All errors return:
```json
{ "detail": "Error message", "path": "/api/v1/..." }
```

Common HTTP codes:
- `422` — Validation error (check request body)
- `404` — Resource not found
- `500` — Internal server error
