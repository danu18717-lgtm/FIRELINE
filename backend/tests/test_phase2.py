"""Phase 2 tests: dataset intelligence, spatial-temporal integration, and ScenarioContext."""

from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def _build_synthetic_dataset_dir(base_dir: Path, shuffle: bool = True) -> Path:
    ds_dir = base_dir / "Fireline_Training_Dataset_v2_fixture"
    (ds_dir / "training").mkdir(parents=True, exist_ok=True)

    # 64x64 static_layers.csv
    rows = []
    for r in range(64):
        for c in range(64):
            rows.append(
                {
                    "row": r,
                    "col": c,
                    "elevation": float(r * 10 + c),
                    "slope": 5.0,
                    "aspect": 90.0,
                    "vegetation_density": 0.7,
                    "fuel_type": 2.0,
                    "fuel_load": 1.5,
                    "moisture": 0.25,
                    "water_barriers": 1 if (r == 0 and c == 0) else 0,
                    "road_barriers": 1 if r == 10 else 0,
                    "settlement_locations": 1 if (r == 60 and c == 60) else 0,
                    "asset_values": 100.0 if (r == 60 and c == 60) else 1.0,
                }
            )
    static_df = pd.DataFrame(rows)
    if shuffle:
        static_df = static_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    static_df.to_csv(ds_dir / "static_layers.csv", index=False)

    # weather_scenarios.csv
    weather_df = pd.DataFrame(
        [
            {
                "scenario_id": "dry_windy",
                "step": 0,
                "temperature_c": 32.0,
                "humidity_pct": 25.0,
                "wind_speed_mps": 8.5,
                "wind_direction_deg": 225.0,
                "precipitation_mm": 0.0,
            },
            {
                "scenario_id": "dry_windy",
                "step": 1,
                "temperature_c": 33.0,
                "humidity_pct": 22.0,
                "wind_speed_mps": 9.0,
                "wind_direction_deg": 230.0,
                "precipitation_mm": 0.0,
            },
        ]
    )
    weather_df.to_csv(ds_dir / "weather_scenarios.csv", index=False)

    # fire_events.csv
    events_df = pd.DataFrame(
        [
            {
                "event_id": "evt_001",
                "scenario_id": "dry_windy",
                "ignition_row": 32,
                "ignition_col": 32,
                "start_step": 0,
            }
        ]
    )
    events_df.to_csv(ds_dir / "fire_events.csv", index=False)

    # firefighting_units.csv
    units_df = pd.DataFrame(
        [
            {
                "unit_id": "crew_alpha",
                "unit_type": "ground_crew",
                "row": 30,
                "col": 30,
                "capacity": 1.0,
                "status": "available",
            }
        ]
    )
    units_df.to_csv(ds_dir / "firefighting_units.csv", index=False)

    # training/fire_states.npz (allow_pickle=False compatible)
    np.savez(
        ds_dir / "training" / "fire_states.npz",
        fire_grid=np.zeros((64, 64), dtype=np.int32),
    )
    return ds_dir


def test_full_scenario_integration_with_shuffled_rows(tmp_path: Path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "approved_dataset_roots", [tmp_path])
    ds_dir = _build_synthetic_dataset_dir(tmp_path, shuffle=True)

    reg_resp = client.post(
        "/datasets/register-directory",
        params={"directory_path": str(ds_dir), "name": "synthetic_v2"},
    )
    assert reg_resp.status_code == 200
    detail = reg_resp.json()
    dataset_id = detail["dataset_id"]
    assert "static_layers.csv" in detail["files"]
    assert "training/fire_states.npz" in detail["files"]
    assert "fire_grid" in detail["npz_keys"]["training/fire_states.npz"]

    # List datasets
    list_resp = client.get("/datasets")
    assert list_resp.status_code == 200
    assert any(d["dataset_id"] == dataset_id for d in list_resp.json())

    # Terrain grids aligned despite shuffled rows: elevation[r][c] == r*10 + c
    terrain_resp = client.get(f"/datasets/{dataset_id}/terrain")
    assert terrain_resp.status_code == 200
    terrain = terrain_resp.json()
    assert terrain["elevation"][5][7] == 57.0
    assert terrain["water_barriers"][0][0] == 1
    assert terrain["settlement_locations"][60][60] == 1

    # Weather timeline & step lookup
    w_resp = client.get(f"/datasets/{dataset_id}/scenarios/dry_windy/weather/1")
    assert w_resp.status_code == 200
    assert w_resp.json()["elapsed_minutes"] == 10
    assert w_resp.json()["weather"]["temperature_c"] == 33.0

    # Initialize ScenarioContext
    ctx_resp = client.post(
        "/scenarios/initialize",
        json={
            "dataset_id": dataset_id,
            "scenario_id": "dry_windy",
            "event_id": "evt_001",
            "random_seed": 123,
        },
    )
    assert ctx_resp.status_code == 200
    ctx = ctx_resp.json()
    assert ctx["initial_fire_grid"][32][32] == 1
    assert len(ctx["available_units"]) == 1
    assert ctx["random_seed"] == 123


def test_quality_report_detects_missing_duplicates_and_invalid_coords(tmp_path: Path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "approved_dataset_roots", [tmp_path])
    ds_dir = tmp_path / "bad_ds"
    ds_dir.mkdir()
    df = pd.DataFrame(
        [
            {"row": 0, "col": 0, "elevation": 10.0},
            {"row": 0, "col": 0, "elevation": 20.0},  # conflicting duplicate
            {"row": 99, "col": 0, "elevation": None},  # out-of-bounds + missing
        ]
    )
    df.to_csv(ds_dir / "static_layers.csv", index=False)

    reg_resp = client.post(
        "/datasets/register-directory",
        params={"directory_path": str(ds_dir)},
    )
    assert reg_resp.status_code == 200
    dataset_id = reg_resp.json()["dataset_id"]

    q_resp = client.get(f"/datasets/{dataset_id}/quality")
    assert q_resp.status_code == 200
    q = q_resp.json()
    assert q["missing_values_total"] == 1
    assert q["invalid_spatial_coordinates"] == 1
    assert q["conflicting_duplicates"] >= 1
    assert q["is_valid"] is False

    # Incomplete grid should be rejected when building terrain
    t_resp = client.get(f"/datasets/{dataset_id}/terrain")
    assert t_resp.status_code == 422


def test_register_directory_rejects_unapproved_path():
    resp = client.post(
        "/datasets/register-directory",
        params={"directory_path": "C:/Windows/System32"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "DATASET_VALIDATION_ERROR"
