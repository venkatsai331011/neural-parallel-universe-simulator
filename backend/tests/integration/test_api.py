"""
Integration Tests — FastAPI Endpoints
"""
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from main import app


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_ok(self, client):
        resp = await client.get("/health/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data

    @pytest.mark.asyncio
    async def test_readiness(self, client):
        resp = await client.get("/health/ready")
        assert resp.status_code == 200
        assert resp.json()["ready"] is True


class TestRootEndpoint:
    @pytest.mark.asyncio
    async def test_root(self, client):
        resp = await client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "Neural Parallel Universe Simulator"
        assert data["status"] == "operational"


class TestSimulateEndpoint:
    @pytest.mark.asyncio
    async def test_quick_simulate_technology(self, client):
        payload = {
            "name": "Test: Internet in 1950",
            "intervention_type": "technology",
            "intervention_year": 1950,
            "intervention_description": "The internet was invented in 1950",
            "magnitude": 0.85,
            "start_year": 1920,
            "end_year": 2050,
        }
        resp = await client.post("/api/v1/simulate/quick", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "scenario_id" in data
        assert "events" in data
        assert "dimension_trajectories" in data
        assert "overall_confidence" in data
        assert len(data["dimension_trajectories"]) == 6
        assert len(data["events"]) >= 1

    @pytest.mark.asyncio
    async def test_quick_simulate_conflict(self, client):
        payload = {
            "name": "No WWII",
            "intervention_type": "conflict",
            "intervention_year": 1939,
            "intervention_description": "World War II never happened",
            "magnitude": -1.0,
            "start_year": 1900,
            "end_year": 2050,
        }
        resp = await client.post("/api/v1/simulate/quick", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["intervention"]["type"] == "conflict"
        assert data["intervention"]["year"] == 1939

    @pytest.mark.asyncio
    async def test_simulate_validation_error(self, client):
        payload = {
            "name": "Bad",
            "intervention_type": "technology",
            "intervention_year": 1500,  # Too early
            "intervention_description": "x" * 5,  # Too short
            "magnitude": 2.5,  # Out of range
        }
        resp = await client.post("/api/v1/simulate/quick", json=payload)
        assert resp.status_code == 422  # Validation error

    @pytest.mark.asyncio
    async def test_confidence_in_valid_range(self, client):
        payload = {
            "name": "Confidence test",
            "intervention_type": "scientific",
            "intervention_year": 1970,
            "intervention_description": "Nuclear fusion power became viable in 1970",
            "magnitude": 0.9,
            "start_year": 1960,
            "end_year": 2050,
        }
        resp = await client.post("/api/v1/simulate/quick", json=payload)
        data = resp.json()
        assert 0.0 <= data["overall_confidence"] <= 1.0


class TestTimelineEndpoints:
    @pytest.mark.asyncio
    async def test_get_presets(self, client):
        resp = await client.get("/api/v1/timeline/presets")
        assert resp.status_code == 200
        data = resp.json()
        assert "presets" in data
        assert len(data["presets"]) >= 4

    @pytest.mark.asyncio
    async def test_get_preset_by_id(self, client):
        resp = await client.get("/api/v1/timeline/presets")
        presets = resp.json()["presets"]
        preset_id = presets[0]["id"]
        resp2 = await client.get(f"/api/v1/timeline/presets/{preset_id}")
        assert resp2.status_code == 200
        assert resp2.json()["id"] == preset_id

    @pytest.mark.asyncio
    async def test_missing_preset_404(self, client):
        resp = await client.get("/api/v1/timeline/presets/nonexistent-id-xyz")
        assert resp.status_code == 404


class TestHistoryEndpoints:
    @pytest.mark.asyncio
    async def test_get_events(self, client):
        resp = await client.get("/api/v1/history/events")
        assert resp.status_code == 200
        data = resp.json()
        assert "events" in data
        assert len(data["events"]) > 0

    @pytest.mark.asyncio
    async def test_events_filter_by_year(self, client):
        resp = await client.get("/api/v1/history/events?year_from=1939&year_to=1945")
        data = resp.json()
        for event in data["events"]:
            assert 1939 <= event["year"] <= 1945

    @pytest.mark.asyncio
    async def test_get_indicators(self, client):
        resp = await client.get("/api/v1/history/indicators?country=WORLD&indicator=GDP")
        assert resp.status_code == 200
        data = resp.json()
        assert "data" in data
        assert len(data["data"]) > 0


class TestMetricsEndpoint:
    @pytest.mark.asyncio
    async def test_metrics_structure(self, client):
        resp = await client.get("/api/v1/metrics/")
        assert resp.status_code == 200
        data = resp.json()
        assert "simulations_total" in data
        assert "avg_confidence" in data
        assert "model_versions" in data
