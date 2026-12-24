"""Tests for the Regional Wildfire Intelligence Engine (U1-U16)."""

from fastapi.testclient import TestClient

from app.main import app
from app.services.regional_intelligence_service import (
    RegionalIntelligenceService,
    get_unit_bounds,
    get_unit_id,
)


def test_unit_partition_covers_4096_cells_without_overlap():
    seen = set()
    for r in range(64):
        for c in range(64):
            uid = get_unit_id(r, c)
            assert uid.startswith("U")
            idx = int(uid[1:])
            assert 1 <= idx <= 16
            r0, r1, c0, c1 = get_unit_bounds(uid)
            assert r0 <= r < r1
            assert c0 <= c < c1
            seen.add((r, c))
    assert len(seen) == 4096


def test_regional_state_transitions_and_prediction_evaluation():
    svc = RegionalIntelligenceService()
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    # Ignite U1 (rows 0..15, cols 0..15) near U1-U2 boundary
    for r in range(4, 9):
        for c in range(10, 16):
            fire_grid[r][c] = 1

    snap0 = svc.update_from_simulation(
        fire_grid=fire_grid,
        step=0,
        elapsed_minutes=0,
        weather={"wind_speed": 20.0, "wind_direction": 90.0},
        strategy="none",
        forecast_horizon_min=60,
    )
    ignited_ids = [u["unit_id"] for u in snap0["currently_ignited"]]
    assert ignited_ids == ["U1"]
    upcoming_ids = [u["unit_id"] for u in snap0["upcoming_ignition"]]
    assert "U2" in upcoming_ids
    assert any(e["source"] == "U1" and e["target"] == "U2" for e in snap0["propagation_network"])
    assert len(snap0["predictions"]) >= 1

    # Advance simulation: U2 ignites at 20 min
    fire_grid[6][16] = 1
    fire_grid[6][17] = 1
    snap2 = svc.update_from_simulation(
        fire_grid=fire_grid,
        step=2,
        elapsed_minutes=20,
        weather={"wind_speed": 20.0, "wind_direction": 90.0},
        strategy="none",
        forecast_horizon_min=60,
    )
    ignited_ids_2 = [u["unit_id"] for u in snap2["currently_ignited"]]
    assert "U1" in ignited_ids_2 and "U2" in ignited_ids_2
    u2_rec = next(u for u in snap2["currently_ignited"] if u["unit_id"] == "U2")
    assert u2_rec["was_previously_predicted"] is True
    assert any(p["target_unit"] == "U2" and p["outcome"] == "Correct prediction" for p in snap2["predictions"])
    assert snap2["prediction_metrics"]["no_intervention"]["precision"] == 1.0


def test_regional_intelligence_endpoint():
    client = TestClient(app)
    resp = client.get("/simulation/regional-intelligence")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["units"]) == 16
    assert "currently_ignited" in data
    assert "upcoming_ignition" in data
    assert "priority_ranking" in data
    assert "propagation_network" in data
    assert "recommendations" in data
    assert "prediction_metrics" in data


def test_ai_ignition_and_explainable_ai_endpoints():
    client = TestClient(app)
    risk = [[0.01 for _ in range(64)] for _ in range(64)]
    risk[10][10] = 0.90
    veg = [[0.7 for _ in range(64)] for _ in range(64)]
    veg[0][0] = 0.0  # non-combustible

    # 1. Reproducible AI ignition
    r1 = client.post("/simulation/ai-ignition", json={"ignition_risk_grid": risk, "vegetation_grid": veg, "seed": 104, "risk_scale": 0.05})
    r2 = client.post("/simulation/ai-ignition", json={"ignition_risk_grid": risk, "vegetation_grid": veg, "seed": 104, "risk_scale": 0.05})
    assert r1.status_code == 200
    assert r1.json()["fire_grid"] == r2.json()["fire_grid"]
    assert r1.json()["fire_grid"][0][0] == 0  # non-combustible excluded

    # 2. No-ignition outcome when risk_scale=0
    r0 = client.post("/simulation/ai-ignition", json={"ignition_risk_grid": risk, "vegetation_grid": veg, "seed": 104, "risk_scale": 0.0})
    assert r0.status_code == 200
    assert r0.json()["ignited_count"] == 0

    # 3. Manual ignition
    rm = client.post("/simulation/manual-ignition", json={"cells": [{"row": 20, "col": 20}], "vegetation_grid": veg})
    assert rm.status_code == 200
    assert rm.json()["ignited_count"] == 1
    assert rm.json()["fire_grid"][20][20] == 1

    # 4. Explainable AI
    elev = [[1500.0 for _ in range(64)] for _ in range(64)]
    moist = [[25.0 for _ in range(64)] for _ in range(64)]
    rx = client.post("/ml/explain/ignition", json={
        "ignition_risk_grid": risk,
        "elevation_grid": elev,
        "vegetation_grid": veg,
        "moisture_grid": moist,
        "weather": {"temperature_c": 32.0, "humidity_pct": 25.0, "wind_speed_mps": 8.0},
        "row": 10,
        "col": 10,
    })
    assert rx.status_code == 200
    xai = rx.json()
    assert xai["predicted_risk"] == 0.9
    assert len(xai["factors_increasing"]) > 0
    assert "limitations" in xai
