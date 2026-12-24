from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from app.api.routes import _reference, dataset_service
from app.services import command
from app.services.regional_intelligence_service import get_unit_bounds, get_unit_id
from app.services.organizer_containment_service import (
    OrganizerResource,
    reachable_targets,
    plan_dispatch,
)


def reference(training=False):
    return dataset_service._get_record(
        _reference("Fireline_Training_Dataset_v2" if training else "organizer_dataset")
    )


def verify(data):
    fire = np.asarray(data["fire"])
    assert len(data["regions"]) == 16
    assert sum(u["estimated_burning_cells"] for u in data["regions"]) == int(
        (fire == 1).sum()
    )
    spread = data["spread"]
    for unit in data["regions"]:
        a, b, c, d = get_unit_bounds(unit["unit_id"])
        assert (fire[a:b, c:d] == 1).sum() == unit["estimated_burning_cells"]
        for h in ("30", "60"):
            actual = (
                spread["horizons"][h]["units"]
                .get(unit["unit_id"], {})
                .get("expected", 0)
            )
            assert actual == unit["predicted_new_" + h + "m"]
    for minute, forecast in spread["horizons"].items():
        for edge in forecast["edges"]:
            source, target = edge["source"], edge["target"]
            a, b, c, d = get_unit_bounds(source)
            assert source != target and (fire[a:b, c:d] == 1).any()
            assert 0 < edge["hits"] <= spread["runs"] and edge["expected"] > 0
            parent, child = edge["witness"]
            assert max(abs(x - y) for x, y in zip(parent, child)) == 1
            assert get_unit_id(*child) == target and fire[tuple(child)] == 0
            assert edge["first_min"] <= int(minute)
            if edge["first_min"] == 10:
                assert fire[tuple(parent)] == 1 and get_unit_id(*parent) == source
        for target, result in forecast["units"].items():
            a, b, c, d = get_unit_bounds(target)
            if not (fire[a:b, c:d] == 1).any():
                attributed = sum(
                    e["expected"] for e in forecast["edges"] if e["target"] == target
                )
                assert attributed == pytest.approx(result["expected"], abs=0.04)


def test_real_organizer_strategies_and_versioning():
    data = command.run(
        reference(),
        dict(scenario="BLIND01", checkpoint=18, mode="operational_ml", strategy="none"),
    )
    verify(data)
    assert data["recommendations"] and all(not r["target"] for r in data["resources"])
    assert data["spread"]["horizons"]["10"]["edges"]
    unassigned = command.advance(data["session"], 0, "none")
    assert all(
        not r["target"] and r["distance_travelled_cells"] == 0
        for r in unassigned["resources"]
    )
    assert [r["unit_id"] for r in data["regions"]] != [
        r["unit_id"] for r in unassigned["regions"]
    ]
    verify(unassigned)
    planned = command.advance(data["session"], 1, "improved_optimized", replan=True)
    assert planned["fire"] == unassigned["fire"]
    with pytest.raises(HTTPException):
        command.advance(data["session"], 1, "none")
    assert any(r["target"] for r in planned["resources"])
    for r in planned["resources"]:
        if r["target"]:
            assert planned["recommendations"][r["unit_id"]]["target"] == r["target"]
            assert r["assigned_geo_unit"] == get_unit_id(*r["target"])
    result = command.advance(planned["session"], 1, "improved_optimized")
    verify(result)
    assert any(r["distance_travelled_cells"] > 0 for r in result["resources"])
    assert sum(u["suppressed"] for u in result["regions"]) == sum(
        r["suppressed_cells"] for r in result["resources"]
    )


def test_training_event_has_real_upcoming_risk():
    data = command.run(
        reference(True), dict(scenario="S1", checkpoint="E001", mode="adaptive_ml")
    )
    verify(data)
    active = {u["unit_id"] for u in data["regions"] if u["estimated_burning_cells"]}
    upcoming = set(data["spread"]["horizons"]["60"]["units"]) - active
    assert upcoming and not data["recommendations"]
    assert all(
        "fuel" not in edge["factors"]
        for edge in data["spread"]["horizons"]["60"]["edges"]
    )


def test_zero_fire_no_edges_or_assignments():
    terrain = pd.read_csv(
        Path(__file__).parents[2] / "organizer_dataset/core_reference/terrain.csv"
    )
    rec = SimpleNamespace(raw_tables={"any": terrain.assign(initial_fire=0)})
    data = command.run(
        rec, dict(scenario="Terrain", checkpoint="Snapshot", mode="adaptive_ml")
    )
    verify(data)
    assert all(
        not h["edges"] and not h["units"] for h in data["spread"]["horizons"].values()
    )


def test_accessibility_priority_and_capacity():
    fire = np.zeros((64, 64), int)
    fire[1, 2] = fire[1, 17] = 1
    water = np.zeros_like(fire)
    r = OrganizerResource("crew", 1, 1, 4, 3, 3, 2)
    routes = reachable_targets([r], fire, water)
    for strategy, expected in [
        ("nearest_greedy", "U1"),
        ("priority_greedy", "U2"),
        ("improved_optimized", "U2"),
    ]:
        plan_dispatch([r], fire, routes, {"U1": 1, "U2": 300}, strategy)
        assert r.assigned_geo_unit == expected
    water[:, 8] = 1
    routes = reachable_targets([r], fire, water)
    plan_dispatch([r], fire, routes, {"U1": 1, "U2": 300}, "improved_optimized")
    assert r.assigned_geo_unit == "U1"
    r.remaining_cooldown = 1
    assert not reachable_targets([r], fire, water)
    r.remaining_cooldown = 0
    r.remaining_capacity_cells = 0
    assert not reachable_targets([r], fire, water)


def test_cal01_checkpoint_30_and_forecast_isolation():
    from copy import deepcopy
    from dataclasses import asdict

    data = command.run(reference(), dict(scenario="CAL01", checkpoint=30,
                       mode="operational_ml", strategy="none"))
    verify(data)
    live = command.sessions[data["session"]]
    before = deepcopy(live)
    assert data["spread"]["active"]
    for horizon, view in data["spread"]["horizons"].items():
        assert set(view["upcoming"]) == set(view["incoming"]) - set(data["spread"]["active"])
        for edge in view["edges"]:
            assert edge["target"] in view["outgoing"][edge["source"]]
            assert edge["source"] in view["incoming"][edge["target"]]
            assert all(route[0] == edge["source"] and route[-1] == edge["target"]
                       for route in edge["paths"])
        print("CAL01", horizon, len(data["spread"]["active"]), len(view["upcoming"]), len(view["edges"]))
    command.run_organizer_forecast(
        live["fire"], live["layers"]["elevation"], live["layers"]["fuel_density"],
        live["layers"]["moisture"], *live["wind"], mode=live["mode"],
        n_runs=3, horizon_steps=6, track_spread=True)
    assert live["step"] == before["step"]
    assert live["rng"].bit_generator.state == before["rng"].bit_generator.state
    np.testing.assert_array_equal(live["fire"], before["fire"])
    assert [asdict(r) for r in live["resources"]] == [asdict(r) for r in before["resources"]]


def test_two_fronts_and_transition():
    # Two opposing fronts at the west and east boundaries of U3.
    s = command.prepare(reference(), "CAL01", 30)
    s.update(mode="physics_only", strategy="none", recon=None)
    s["fire"].fill(0)
    s["fire"][0:16, 31] = s["fire"][0:16, 48] = 1
    s["fire"][2, 38] = 2
    for name, value in [("fuel_density", 1), ("moisture", 0), ("elevation", 0)]:
        s["layers"][name] = np.full((64, 64), value, dtype=float)
    s["wind"] = [np.zeros((64,64)), np.zeros((64,64))]
    initial = command.snapshot(s)
    verify(initial)
    view = initial["spread"]["horizons"]["10"]
    assert initial["spread"]["active"] == ["U2", "U4"]
    assert view["upcoming"].count("U3") == 1
    assert set(view["incoming"]["U3"]) == {"U2", "U4"}
    assert "U3" in view["outgoing"]["U2"]
    assert any(e["paths"] == [["U2", "U3"]] for e in view["edges"])
    assert {"U2", "U3"} <= {u["unit_id"] for u in initial["regions"] if u["priority_rank"]}
    assert all(not r["target"] for r in initial["resources"])
    command.sessions["two-front-test"] = s
    try:
        after = command.advance("two-front-test", 0, "none")
        verify(after)
        assert "U3" in after["spread"]["active"]
        assert all("U3" not in v["upcoming"] for v in after["spread"]["horizons"].values())
        assert all(not r["target"] and not r["distance_travelled_cells"]
                   and not r["suppressed_cells"] for r in after["resources"])
    finally:
        command.sessions.pop("two-front-test", None)


def test_indirect_spread_keeps_intermediate_region():
    from app.services.organizer_simulation_service import SpreadLedger
    fire = np.zeros((64,64), int)
    fire[15,31] = 1
    ledger = SpreadLedger(1, None)
    ledger.begin(0)
    ledger.minute = 10
    ledger((15,31), (16,31), (1,0,0,0))
    ledger.minute = 20
    ledger((16,31), (16,32), (1,0,0,0))
    forecasts = ledger.report(fire)["horizons"]
    assert "U7" not in forecasts["10"]["upcoming"]
    assert any(e["paths"] == [["U2","U6","U7"]] for e in forecasts["30"]["edges"])
