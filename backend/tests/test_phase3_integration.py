"""Phase 2.1 & Phase 3 integration tests against actual Fireline_Training_Dataset_v2 and deploy_fireline."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app.main import app
from deploy_fireline.feature_engineering import feature_engineering

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ACTUAL_DATASET_DIR = REPO_ROOT / "Fireline_Training_Dataset_v2"


def test_actual_dataset_registration_and_three_scenarios():
    reg_resp = client.post(
        "/datasets/register-directory",
        params={"directory_path": str(ACTUAL_DATASET_DIR), "name": "Fireline_Training_Dataset_v2"},
    )
    assert reg_resp.status_code == 200
    detail = reg_resp.json()
    dataset_id = detail["dataset_id"]

    # Verify 4,096 cells & terrain alignment
    terrain_resp = client.get(f"/datasets/{dataset_id}/terrain")
    assert terrain_resp.status_code == 200
    terrain = terrain_resp.json()
    assert len(terrain["elevation"]) == 64
    assert len(terrain["elevation"][0]) == 64

    # Verify scenarios, events, resources
    scenarios = client.get(f"/datasets/{dataset_id}/scenarios").json()
    assert len(scenarios) == 5
    events = client.get(f"/datasets/{dataset_id}/events").json()
    assert len(events) == 60
    units = client.get(f"/datasets/{dataset_id}/resources").json()
    assert len(units) == 6

    # Initialize 3 actual fire-event scenarios
    for evt in events[:3]:
        scen_id = evt["scenario_id"] or scenarios[0]
        ctx_resp = client.post(
            "/scenarios/initialize",
            json={
                "dataset_id": dataset_id,
                "scenario_id": scen_id,
                "event_id": evt["event_id"],
                "random_seed": 42,
            },
        )
        assert ctx_resp.status_code == 200
        ctx = ctx_resp.json()
        assert len(ctx["initial_fire_grid"]) == 64
        assert len(ctx["weather_timeline"]) == 144


def test_raw_messy_quality_report(tmp_path: Path, monkeypatch):
    from app.config import settings
    raw_dir = ACTUAL_DATASET_DIR / "raw_messy"
    monkeypatch.setattr(settings, "approved_dataset_roots", [ACTUAL_DATASET_DIR, raw_dir])
    reg_resp = client.post(
        "/datasets/register-directory",
        params={"directory_path": str(raw_dir), "name": "raw_messy"},
    )
    assert reg_resp.status_code == 200
    q = reg_resp.json()["quality_report"]
    assert q["total_rows"] > 0
    assert q["missing_values_total"] > 0 or q["duplicate_rows"] > 0 or len(q["warnings"]) > 0


def test_ml_predictions_and_eligibility_masking():
    status_resp = client.get("/ml/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["available"] is True

    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1  # single burning cell

    payload = {
        "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.6 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[15.0 for _ in range(64)] for _ in range(64)],
        "fire_grid": fire_grid,
        "weather": {
            "temperature_c": 30.0,
            "humidity_pct": 30.0,
            "wind_speed_mps": 6.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
    }

    ign_resp = client.post("/ml/predict/ignition", json=payload)
    assert ign_resp.status_code == 200
    ign_grid = np.array(ign_resp.json()["risk_grid"])
    assert ign_grid.shape == (64, 64)
    assert np.all(np.isfinite(ign_grid))
    assert np.all((ign_grid >= 0.0) & (ign_grid <= 1.0))

    prop_resp = client.post("/ml/predict/propagation", json=payload)
    assert prop_resp.status_code == 200
    prop_grid = np.array(prop_resp.json()["risk_grid"])
    assert prop_grid.shape == (64, 64)
    assert np.all(np.isfinite(prop_grid))
    assert np.all((prop_grid >= 0.0) & (prop_grid <= 1.0))
    # Ineligible cell (0,0) far from fire must be 0.0
    assert prop_grid[0, 0] == 0.0
    # Burning cell itself (32,32) must be 0.0
    assert prop_grid[32, 32] == 0.0

    vuln_resp = client.post("/ml/predict/vulnerability", json=payload)
    assert vuln_resp.status_code == 200
    assert vuln_resp.json()["metadata"]["calibrated"] is False


def test_missing_critical_features_raises_error():
    bad_df = pd.DataFrame([{"elevation_m": 2000.0}])
    with pytest.raises(ValueError, match="Missing required features"):
        feature_engineering(bad_df, is_spread=False)
