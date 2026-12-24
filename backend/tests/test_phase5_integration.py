"""Phase 5 integration tests: TeammateSimulationAdapter, deterministic replay, and baseline vs optimised."""

from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ACTUAL_DATASET_DIR = REPO_ROOT / "Fireline_Training_Dataset_v2"


def test_simulation_lifecycle_and_deterministic_replay():
    status_resp = client.get("/simulation/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["available"] is True

    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1

    init_payload = {
        "random_seed": 42,
        "fire_grid": fire_grid,
        "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.7 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[15.0 for _ in range(64)] for _ in range(64)],
        "weather": {
            "temperature_c": 32.0,
            "humidity_pct": 25.0,
            "wind_speed_mps": 6.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
        "agents": [],
    }

    r1 = client.post("/simulation/initialize", json=init_payload)
    assert r1.status_code == 200
    s1 = client.post("/simulation/step", json={"steps": 5}).json()

    # Reset and replay with same seed -> identical burned_area_ha
    client.post("/simulation/reset")
    s2 = client.post("/simulation/step", json={"steps": 5}).json()
    assert s1["metrics"]["burned_area_ha"] == s2["metrics"]["burned_area_ha"]
    assert s1["simulation_step"] == 5


def test_baseline_vs_optimised_comparison():
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1

    comp_req = {
        "init_config": {
            "random_seed": 123,
            "fire_grid": fire_grid,
            "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
            "vegetation_grid": [[0.8 for _ in range(64)] for _ in range(64)],
            "moisture_grid": [[10.0 for _ in range(64)] for _ in range(64)],
            "weather": {
                "temperature_c": 35.0,
                "humidity_pct": 20.0,
                "wind_speed_mps": 8.0,
                "wind_direction_deg": 180.0,
                "precipitation_mm": 0.0,
            },
            "agents": [],
        },
        "horizon_steps": 6,
        "optimised_actions": [
            {"action_type": "firebreak", "target_row": 31, "target_col": 32, "radius_cells": 2},
            {"action_type": "extinguish", "target_row": 32, "target_col": 32, "radius_cells": 1},
        ],
    }

    resp = client.post("/metrics/compare", json=comp_req)
    assert resp.status_code == 200
    data = resp.json()
    assert data["random_seed"] == 123
    assert data["horizon_steps"] == 6
    assert data["optimised_metrics"]["burned_area_ha"] <= data["baseline_metrics"]["burned_area_ha"]


def test_end_to_end_actual_events_e001_e020_e040():
    reg = client.post(
        "/datasets/register-directory",
        params={"directory_path": str(ACTUAL_DATASET_DIR), "name": "v2_e2e"},
    ).json()
    ds_id = reg["dataset_id"]
    events = {e["event_id"]: e for e in client.get(f"/datasets/{ds_id}/events").json()}

    for eid in ("E001", "E020", "E040"):
        ev = events[eid]
        ctx = client.post(
            "/scenarios/initialize",
            json={
                "dataset_id": ds_id,
                "scenario_id": ev["scenario_id"],
                "event_id": eid,
                "random_seed": 42,
            },
        ).json()
        sg = ctx["static_grids"]
        w = ctx["weather_timeline"][0]["weather"]
        init_res = client.post(
            "/simulation/initialize",
            json={
                "random_seed": 42,
                "fire_grid": ctx["initial_fire_grid"],
                "elevation_grid": sg["elevation"],
                "vegetation_grid": sg["vegetation_density"],
                "moisture_grid": sg["moisture"],
                "weather": w,
                "agents": [],
            },
        )
        assert init_res.status_code == 200
        step_res = client.post("/simulation/step", json={"steps": 3})
        assert step_res.status_code == 200
        assert step_res.json()["simulation_step"] == 3
