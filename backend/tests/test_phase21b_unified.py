"""Phase 21B tests: unified intelligent propagation routing."""

from fastapi.testclient import TestClient
from app.main import app


def test_unified_adaptive_propagation_endpoint():
    client = TestClient(app)

    # 1. Complete 5/5 features -> operational_logistic_regression
    r1 = client.post("/ml/predict/adaptive-propagation", json={
        "fuel_density": 0.8, "moisture": 15.0, "slope_deg": 10.0,
        "wind_toward_target_ms": 5.0, "distance_m": 100.0, "extra_col": 123,
    })
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["selected_model"] == "operational_logistic_regression"
    assert d1["ignored_attributes"] == ["extra_col"]
    assert d1["completeness_pct"] == 100.0

    # 2. Incomplete 3/5 features -> adaptive_hist_gradient_boosting
    r2 = client.post("/ml/predict/adaptive-propagation", json={
        "fuel_density": 0.8, "wind_toward_target_ms": 5.0, "distance_m": 100.0,
    })
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["selected_model"] == "adaptive_hist_gradient_boosting"
    assert d2["completeness_pct"] == 60.0
    assert len(d2["recommendations"]) == 2

    # 3. 0/5 features -> insufficient_information
    r3 = client.post("/ml/predict/adaptive-propagation", json={"extra_col": 1})
    assert r3.status_code == 200
    assert r3.json()["selected_model"] == "insufficient_information"
    assert r3.json()["transition_score"] is None



def test_step_organizer_fire_batches_adaptive_transitions(monkeypatch):
    import numpy as np
    from app.services.organizer_simulation_service import step_organizer_fire
    from app.services.organizer_simulation_service import get_predictor

    model = get_predictor("adaptive_ml").model
    calls = []
    original = model.predict_proba

    def spy_predict(batch):
        calls.append(batch.copy())
        return original(batch)

    monkeypatch.setattr(model, "predict_proba", spy_predict)

    fg = np.zeros((4, 4), dtype=int)
    fg[1, 1] = 1
    elev = np.full((4, 4), 100.0)
    fuel = np.full((4, 4), 0.7)
    moist = np.full((4, 4), 0.2)
    wu = np.full((4, 4), 2.0)
    wv = np.full((4, 4), 1.0)
    rng = np.random.default_rng(42)

    fg_next = step_organizer_fire(fg, elev, fuel, moist, wu, wv, rng, mode="adaptive_ml")
    assert fg_next.shape == (4, 4)
    assert len(calls) == 1
    assert calls[0].shape == (8, 5)
    np.testing.assert_allclose(calls[0][:, :2], [[.7, .2]] * 8)



def test_adaptive_initialize_complete_partial_insufficient():
    import io
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)

    # 1. Complete single-point ignition CSV with extra irrelevant column
    csv_complete = (
        "row,col,elevation_m,fuel_density,moisture,wind_u,wind_v,initial_fire,irrelevant_col\n"
        "10,10,250.0,0.8,0.2,2.5,1.0,1,foo\n"
        "10,11,255.0,0.75,0.22,2.5,1.0,0,bar\n"
    )
    up1 = client.post("/datasets/upload", files={"file": ("complete.csv", io.BytesIO(csv_complete.encode()), "text/csv")})
    assert up1.status_code == 200
    did1 = up1.json()["dataset_id"]
    res1 = client.post(f"/datasets/{did1}/adaptive-initialize", json={"strategy": "nearest_greedy"})
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["status"] == "ready"
    assert d1["missing_optional"] == []
    assert d1["estimated_burning_cells"] == 1

    # 2. Partial CSV (missing moisture & wind -> recommendation modal)
    csv_partial = "row,col,elevation_m,fuel_density,initial_fire\n5,5,120.0,0.7,1\n"
    up2 = client.post("/datasets/upload", files={"file": ("partial.csv", io.BytesIO(csv_partial.encode()), "text/csv")})
    assert up2.status_code == 200
    did2 = up2.json()["dataset_id"]
    res2 = client.post(f"/datasets/{did2}/adaptive-initialize", json={})
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["status"] == "partial"
    assert len(d2["missing_optional"]) >= 1

    # 3. Insufficient CSV (no terrain or fuel)
    csv_insuff = "row,col,notes\n1,1,hello\n"
    up3 = client.post("/datasets/upload", files={"file": ("insuff.csv", io.BytesIO(csv_insuff.encode()), "text/csv")})
    assert up3.status_code == 200
    did3 = up3.json()["dataset_id"]
    res3 = client.post(f"/datasets/{did3}/adaptive-initialize", json={})
    assert res3.status_code == 200
    assert res3.json()["status"] == "insufficient"
