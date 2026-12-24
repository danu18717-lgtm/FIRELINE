"""Phase 20B end-to-end integration test for POST /organizer/pipeline."""

from fastapi.testclient import TestClient
from app.main import app


def test_organizer_e2e_pipeline_endpoint():
    client = TestClient(app)
    resp = client.post("/organizer/pipeline", json={"scenario_id": "CAL01", "cutoff_step": 18, "strategy": "nearest_greedy"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario_id"] == "CAL01"
    assert len(data["regional_intelligence"]["ranked_units"]) == 16
    assert len(data["resources"]) == 6
    assert data["forecast"]["mode"] == "physics_only"
    assert data["forecast"]["agg_method"] == "noisy_or"


def test_global_and_regional_active_fire_count_parity():
    from app.api.dependencies import regional_intelligence_service, simulation_service
    from app.schemas.contracts import SimulationInitRequest

    client = TestClient(app)
    fg = [[0 for _ in range(64)] for _ in range(64)]
    fg[10][10] = 1
    fg[20][20] = 1
    client.post("/simulation/initialize", json={
        "random_seed": 42,
        "fire_grid": fg,
        "elevation_grid": [[1500.0 for _ in range(64)] for _ in range(64)],
        "vegetation_grid": [[0.7 for _ in range(64)] for _ in range(64)],
        "moisture_grid": [[20.0 for _ in range(64)] for _ in range(64)],
        "weather": {"temperature_c": 28.0, "humidity_pct": 35.0, "wind_speed_mps": 5.0, "wind_direction_deg": 90.0, "precipitation_mm": 0.0},
        "agents": [],
    })
    for _ in range(3):
        st = client.post("/simulation/step", json={"steps": 1}).json()
        ri = client.get("/simulation/regional-intelligence").json()
        grid_active = sum(1 for row in st["fire_grid"] for c in row if c == 1)
        reg_active = sum(u["active_burning_cells"] for u in ri["currently_ignited"])
        assert st["metrics"]["active_fire_cells"] == grid_active
        assert reg_active == grid_active


def test_zip_and_npz_upload_and_safety(tmp_path):
    import io
    import zipfile
    import numpy as np

    client = TestClient(app)

    # 1. Valid nested organizer-style ZIP upload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in ["calibration_truth.csv", "checkpoints.csv", "scenario_catalog.csv", "sensor_sources.csv", "thermal_packets.csv", "weather_packets.csv"]:
            zf.writestr(f"organizer_dataset/{name}", "a,b\n1,2\n")
        zf.writestr("organizer_dataset/core_reference/terrain.csv", "cell_id,elevation\nC0000,1500\n")
    buf.seek(0)
    r_zip = client.post("/datasets/upload", files={"file": ("organizer_dataset.zip", buf, "application/zip")})
    assert r_zip.status_code == 200
    data = r_zip.json()
    assert data["row_count"] == 7
    assert "organizer_observation_packets" in data["columns"][0]["sample_values"]

    # 2. Malformed ZIP rejected
    r_bad = client.post("/datasets/upload", files={"file": ("bad.zip", io.BytesIO(b"not-a-zip"), "application/zip")})
    assert r_bad.status_code in (400, 422)

    # 3. Path traversal ZIP rejected
    buf_trav = io.BytesIO()
    with zipfile.ZipFile(buf_trav, "w") as zf:
        zf.writestr("../evil.csv", "a,b\n1,2\n")
    buf_trav.seek(0)
    r_trav = client.post("/datasets/upload", files={"file": ("trav.zip", buf_trav, "application/zip")})
    assert r_trav.status_code in (400, 422)

    # 4. Valid NPZ upload
    npz_buf = io.BytesIO()
    np.savez(npz_buf, fire_grid=np.zeros((64, 64), dtype=int))
    npz_buf.seek(0)
    r_npz = client.post("/datasets/upload", files={"file": ("state.npz", npz_buf, "application/octet-stream")})
    assert r_npz.status_code == 200
    assert any(c["name"] == "fire_grid" for c in r_npz.json()["columns"])
