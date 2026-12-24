from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from app.services import command


def record():
    r, c = np.indices((64, 64))
    df = pd.DataFrame(
        dict(
            row=r.ravel(),
            col=c.ravel(),
            elevation_m=r.ravel() * 5,
            fuel_density=0.8,
            moisture=0.2,
            wind_u=1,
            wind_v=2,
            initial_fire=(r + c == 0).ravel().astype(int),
            extra=3,
        )
    )
    return SimpleNamespace(raw_tables={"nested/unknown.csv": df}), df


def test_registered_inputs_and_isolation():
    rec, df = record()
    args = dict(scenario="Terrain", checkpoint="Snapshot")
    preview = command.run(rec, args)
    assert preview["layers"]["elevation"][10][0] == 50
    assert preview["info"]["ignored"] == ["extra"]
    assert len(preview["info"]["present"]) == 5
    a = command.run(rec, dict(args, mode="operational_ml"))
    df.drop(columns=["moisture"], inplace=True)
    b = command.run(rec, dict(args, mode="adaptive_ml"))
    assert b["info"]["missing"] == ["moisture"]
    assert b["info"]["modes"] == ["adaptive_ml"]
    assert b["info"]["gains"]["moisture"] is not None
    assert command.advance(a["session"], 0, "none")["step"] == 1
    with pytest.raises(HTTPException):
        command.advance(a["session"], 0, "none")
    for i in range(3):
        result = command.advance(b["session"], i, "none")
        assert result["step"] == i + 1
        assert sum(u["estimated_burning_cells"] for u in result["regions"]) == int(
            (np.asarray(result["fire"]) == 1).sum()
        )
    df.drop(columns=["fuel_density", "initial_fire"], inplace=True)
    terrain = command.run(rec, args)
    assert not terrain["info"]["modes"] and terrain["fire"] is None
    assert terrain["layers"]["elevation"] == preview["layers"]["elevation"]


def test_rectangular_preview():
    df = pd.DataFrame(
        dict(
            x_m=[20, 10, 20, 10, 20, 10],
            y_m=[0, 0, 1, 1, 2, 2],
            elevation=[2, 1, 4, 3, 6, 5],
        )
    )
    result = command.run(
        SimpleNamespace(raw_tables={"other": df}),
        dict(scenario="Terrain", checkpoint="Snapshot"),
    )
    assert result["layers"]["elevation"] == [[1, 2], [3, 4], [5, 6]]
    assert not result["info"]["modes"]


def test_http_dispatch_serializes_resource_targets():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    key = client.get("/command/reference/organizer_dataset").json()["dataset_id"]
    payload = dict(scenario="CAL01", checkpoint=18, mode="operational_ml")
    start = client.post("/command/" + key, json=payload).json()
    assert len(start["resources"]) == 6
    assert all(u["distance_travelled_cells"] == 0 for u in start["resources"])
    path = "/command/session/" + start["session"] + "/0?strategy=nearest_greedy"
    response = client.post(path)
    assert response.status_code == 200
    assert any(u["distance_travelled_cells"] > 0 for u in response.json()["resources"])
    assert client.post(path).status_code == 409


def test_training_event_modes_preserve_missing_fuel():
    from app.api.routes import _reference, dataset_service

    rec = dataset_service._get_record(_reference("Fireline_Training_Dataset_v2"))
    args = dict(scenario="S1", checkpoint="E001")
    view = command.run(rec, args)
    assert view["info"]["modes"] == ["adaptive_ml", "physics_only"]
    assert "fuel_density" not in view["layers"]
    for mode in view["info"]["modes"]:
        start = command.run(rec, dict(args, mode=mode))
        assert all(u["vulnerability_score"] is None for u in start["regions"])
        assert command.advance(start["session"], 0, "none")["step"] == 1
