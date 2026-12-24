"""Phase 4 tests: asset-weighted vulnerability, ignition masking, and evaluation metrics."""

import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.schemas.contracts import SimulationMetrics

client = TestClient(app)


def test_vulnerability_asset_weighting_and_ignition_masking():
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1  # burning
    fire_grid[31][31] = 2  # burned

    asset_grid = [[1.0 for _ in range(64)] for _ in range(64)]
    asset_grid[32][33] = 50.0  # high-value settlement adjacent to fire

    payload = {
        "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.6 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[15.0 for _ in range(64)] for _ in range(64)],
        "fire_grid": fire_grid,
        "asset_value_grid": asset_grid,
        "weather": {
            "temperature_c": 30.0,
            "humidity_pct": 30.0,
            "wind_speed_mps": 6.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
    }

    ign = np.array(client.post("/ml/predict/ignition", json=payload).json()["risk_grid"])
    prop = np.array(client.post("/ml/predict/propagation", json=payload).json()["risk_grid"])
    vuln = np.array(client.post("/ml/predict/vulnerability", json=payload).json()["risk_grid"])

    # Burning and burned cells must be masked to 0.0 for ignition
    assert ign[32, 32] == 0.0
    assert ign[31, 31] == 0.0

    # Asset weighting: vulnerability at (32, 33) must be 50x propagation
    assert prop[32, 33] > 0.0
    assert np.isclose(vuln[32, 33], prop[32, 33] * 50.0, rtol=1e-5)
    assert vuln[32, 33] > prop[32, 33]


def test_simulation_metrics_schema_supports_all_evaluation_fields():
    m = SimulationMetrics(
        burned_area_ha=12.5,
        active_fire_cells=4,
        contained_cells=10,
        containment_rate=0.71,
        steps_elapsed=6,
        elapsed_minutes=60,
        containment_time_minutes=60,
        asset_damage=250.0,
        water_consumed_litres=1200.0,
        agent_travel_distance_cells=18.5,
        resource_utilisation=0.85,
        computational_latency_ms=42.3,
    )
    assert m.containment_time_minutes == 60
    assert m.water_consumed_litres == 1200.0
