"""Automated tests for FIRELINE Phase 1 backend."""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def _make_grid(value: float = 0.0, size: int = 64):
    return [[value for _ in range(size)] for _ in range(size)]


def _make_int_grid(value: int = 0, size: int = 64):
    return [[value for _ in range(size)] for _ in range(size)]


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["grid_shape"] == [64, 64]
    assert data["cell_size_meters"] == 100.0
    assert data["step_duration_minutes"] == 10
    assert "ml" in data["engines"]
    assert "simulation" in data["engines"]


def test_dataset_upload_and_mapping():
    csv_content = b"lat,lon,temp_c,humidity,fuel\n11.4,76.7,28.5,45.0,0.8\n11.5,76.8,,50.0,0.6\n"
    upload_resp = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", csv_content, "text/csv")},
    )
    assert upload_resp.status_code == 200
    info = upload_resp.json()
    assert info["row_count"] == 2
    assert info["column_count"] == 5
    assert info["missing_values_total"] == 1
    assert len(info["warnings"]) >= 1

    dataset_id = info["dataset_id"]
    map_resp = client.post(
        "/datasets/mapping",
        json={
            "dataset_id": dataset_id,
            "column_mapping": {
                "temp_c": "temperature_c",
                "humidity": "humidity_pct",
                "fuel": "vegetation_grid",
            },
        },
    )
    assert map_resp.status_code == 200
    mapped = map_resp.json()
    assert mapped["status"] == "configured"
    assert "temperature_c" in mapped["mapped_fields"]


def test_ml_unavailable_returns_503(monkeypatch):
    from app.api.dependencies import ml_adapter
    monkeypatch.setattr(ml_adapter, "_predictor", None)
    payload = {
        "elevation_grid": _make_grid(100.0),
        "vegetation_grid": _make_grid(0.5),
        "moisture_grid": _make_grid(0.2),
        "weather": {
            "temperature_c": 30.0,
            "humidity_pct": 35.0,
            "wind_speed_mps": 5.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
    }
    resp = client.post("/ml/predict/ignition", json=payload)
    assert resp.status_code == 503
    assert resp.json()["error"] == "ENGINE_UNAVAILABLE"


def test_simulation_unavailable_returns_503(monkeypatch):
    from app.api.dependencies import simulation_adapter
    from app.core.exceptions import EngineUnavailableError

    def _raise(*args, **kwargs):
        raise EngineUnavailableError("Simulation Engine", "Mocked unavailable")

    monkeypatch.setattr(simulation_adapter, "initialize", _raise)
    payload = {
        "random_seed": 42,
        "fire_grid": _make_int_grid(0),
        "elevation_grid": _make_grid(100.0),
        "vegetation_grid": _make_grid(0.5),
        "moisture_grid": _make_grid(0.2),
        "weather": {
            "temperature_c": 30.0,
            "humidity_pct": 35.0,
            "wind_speed_mps": 5.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
        "agents": [],
    }
    resp = client.post("/simulation/initialize", json=payload)
    assert resp.status_code == 503
    assert resp.json()["error"] == "ENGINE_UNAVAILABLE"


def test_grid_shape_validation_rejects_non_64x64():
    payload = {
        "elevation_grid": _make_grid(100.0, size=32),
        "vegetation_grid": _make_grid(0.5, size=64),
        "moisture_grid": _make_grid(0.2, size=64),
        "weather": {
            "temperature_c": 30.0,
            "humidity_pct": 35.0,
            "wind_speed_mps": 5.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
    }
    resp = client.post("/ml/predict/ignition", json=payload)
    assert resp.status_code == 422
