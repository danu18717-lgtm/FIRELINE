from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.api.routes import _reference, dataset_service
from app.services import command
from app.services.command_benchmark import compare
from app.services.command_environment import refresh_weather


def reference(name):
    return dataset_service._get_record(_reference(name))


def test_weather_causal_and_held():
    s = command.prepare(reference("FIRELINE_Mountain_Test"), "CAL01", 30)
    old = s["wind"][0].copy()
    packets = s["weather_source"]["packets"]
    new = packets[packets.event_step == 30].copy()
    new["packet_id"] += "-delayed"
    new["wind_speed"] = 3
    new["wind_from_deg"] = 90
    new["event_step"] = 31
    new["available_step"] = 32
    s["weather_source"]["packets"] = pd.concat([packets,new])
    s["step"] = 1
    refresh_weather(s)
    np.testing.assert_array_equal(old, s["wind"][0])
    assert s["conditions"]["age_min"] == 10
    s["step"] = 2
    refresh_weather(s)
    assert s["conditions"]["direction"] == 90
    assert s["conditions"]["speed"] == 3


def test_comparison_isolated_and_reproducible():
    record = reference("FIRELINE_Mountain_Test")
    args = dict(scenario="CAL01", checkpoint=30, mode="physics_only", steps=3, seed=42)
    before = set(command.sessions)
    rows = compare(record,args)
    assert rows == compare(record,args)
    assert set(command.sessions) == before
    assert {r["strategy"] for r in rows} == command.strategies
    assert len({r["series"][0] for r in rows}) == 1
    assert not rows[0]["capacity"] and not rows[0]["travel_m"]
    for row in rows:
        assert row["affected"] == row["active"] + row["burned_out"] + row["suppressed"]
        assert row["capacity"] == row["suppressed"]
        assert len(row["series"]) == 4
    with pytest.raises(ValueError):
        compare(record,dict(args,steps=999))


def test_manual_ignition_without_fabricating_observations():
    y, x = np.indices((64,64))
    terrain = pd.DataFrame(dict(row=y.ravel(), col=x.ravel(), elevation_m=100,
                               fuel_density=.9, moisture=.3))
    terrain.loc[0,"fuel_density"] = 0
    record = SimpleNamespace(raw_tables={"terrain":terrain})
    preview = command.prepare(record,"Terrain","Snapshot")
    assert preview["fire"] is None and preview["info"]["can_seed"]
    with pytest.raises(ValueError):
        command.prepare(record,"Terrain","Snapshot",[0,0])
    seeded = command.prepare(record,"Terrain","Snapshot",[1,2])
    assert seeded["fire"].sum() == seeded["fire"][1,2] == 1
    assert command.snapshot(seeded)["origin"] == "Manual simulation start"
    assert seeded["info"]["modes"] == ["adaptive_ml"]


def test_ignition_and_reach_layers_are_separate():
    record = reference("Fireline_Training_Dataset_v2")
    s = command.initial_state(record,dict(scenario="S1",checkpoint="E001",mode="adaptive_ml"))
    first = command.snapshot(s)
    risk = np.asarray(first["ignition_grid"])
    assert risk.shape == (64,64) and 0 < risk.max() <= 1
    assert not risk[s["fire"] != 0].any()
    reach = np.asarray(first["spread"]["horizons"]["60"]["reach"])
    assert reach.shape == (64,64) and reach.max() <= 3
    assert not reach[s["fire"] != 0].any()
    command.tick(s)
    assert s["conditions"] != first["conditions"]
