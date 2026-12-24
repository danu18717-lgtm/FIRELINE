"""Tests for closed-loop simulation, A* pathfinding, movement limits, and containment time."""

import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.services.pathfinding import astar_path, move_agent_step

client = TestClient(app)


def test_astar_avoids_obstacles_and_respects_movement_budget():
    fire_grid = np.zeros((64, 64), dtype=int)
    non_fuel = np.zeros((64, 64), dtype=bool)
    non_fuel[10, 11] = True  # obstacle between (10,10) and (10,12)

    path = astar_path((10, 10), (10, 12), fire_grid, non_fuel_mask=non_fuel)
    assert (10, 11) not in path
    assert path[-1] == (10, 12)

    # Movement budget of 1.0 cell/step -> cannot teleport 5 cells
    new_pos, dist_m = move_agent_step((10, 10), (10, 15), "ground_crew", 1.0, fire_grid)
    assert new_pos == (10, 11)
    assert dist_m == 100.0


def test_closed_loop_multi_step_moves_agents_and_tracks_first_containment():
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1

    init_payload = {
        "random_seed": 42,
        "fire_grid": fire_grid,
        "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.5 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[20.0 for _ in range(64)] for _ in range(64)],
        "weather": {
            "temperature_c": 25.0,
            "humidity_pct": 50.0,
            "wind_speed_mps": 2.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
        "agents": [
            {
                "agent_id": "U1",
                "agent_type": "ground_crew",
                "row": 30,
                "col": 32,
                "status": "available",
                "capacity": 1.0,
                "metadata": {"speed_cells_per_step": 1.0, "suppression_radius_cells": 1.0, "cooldown_steps": 1},
            }
        ],
    }

    client.post("/simulation/initialize", json=init_payload)
    res = client.post("/simulation/step", json={"steps": 10}).json()

    assert res["simulation_step"] == 10
    assert res["metrics"]["custom_metrics"]["dispatch_cycles"] == 10.0
    assert res["metrics"]["agent_travel_distance_cells"] > 0.0
    # Agent started at (30,32), moved to (31,32) in step 1 and suppressed; containment_time < 100 min
    if res["metrics"]["containment_time_minutes"] is not None:
        assert res["metrics"]["containment_time_minutes"] < 100


def test_closed_loop_optimised_invokes_ml_and_baseline_does_not(monkeypatch):
    from app.api.dependencies import ml_adapter, simulation_adapter

    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1

    init_payload = {
        "random_seed": 42,
        "fire_grid": fire_grid,
        "elevation_grid": [[2000.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.5 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[20.0 for _ in range(64)] for _ in range(64)],
        "weather": {
            "temperature_c": 25.0,
            "humidity_pct": 50.0,
            "wind_speed_mps": 2.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        },
        "agents": [
            {
                "agent_id": "U1",
                "agent_type": "ground_crew",
                "row": 30,
                "col": 32,
                "status": "available",
                "capacity": 1.0,
                "metadata": {"speed_cells_per_step": 1.0, "suppression_radius_cells": 1.0, "cooldown_steps": 0},
            }
        ],
    }

    # Baseline: 0 ML inference calls
    simulation_adapter._strategy = "baseline"
    client.post("/simulation/initialize", json=init_payload)
    b_res = client.post("/simulation/step", json={"steps": 2}).json()
    assert b_res["metrics"]["custom_metrics"]["ml_inference_calls"] == 0.0

    # Optimised: 2 ML inference calls per step (propagation + vulnerability)
    simulation_adapter._strategy = "optimised"
    client.post("/simulation/initialize", json=init_payload)
    o_res = client.post("/simulation/step", json={"steps": 2}).json()
    assert o_res["metrics"]["custom_metrics"]["ml_inference_calls"] == 4.0

    # Unavailable ML engine must raise 503 for optimised (no silent fallback)
    monkeypatch.setattr(ml_adapter, "_predictor", None)
    client.post("/simulation/initialize", json=init_payload)
    err_res = client.post("/simulation/step", json={"steps": 1})
    assert err_res.status_code == 503


def test_hybrid_dispatch_combines_suppression_and_firebreaks():
    from app.schemas.contracts import AgentState
    from app.services.dispatch_service import MultiAgentDispatchService

    svc = MultiAgentDispatchService()
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[32][32] = 1  # 1 burning cell

    prop = [[0.0 for _ in range(64)] for _ in range(64)]
    prop[32][33] = 0.85
    prop[33][32] = 0.70

    agents = [
        AgentState(agent_id="U1", agent_type="ground_crew", row=31, col=32, status="available", capacity=1.0),
        AgentState(agent_id="U2", agent_type="ground_crew", row=31, col=33, status="available", capacity=1.0),
        AgentState(agent_id="U3", agent_type="ground_crew", row=32, col=34, status="available", capacity=1.0),
    ]

    actions = svc.select_targets_hybrid(agents, fire_grid, propagation_map=prop)
    assert len(actions) == 3
    types = {a.action_type for a in actions}
    assert "extinguish" in types
    assert "firebreak" in types
