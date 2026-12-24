"""Phase 19B tests: dataset-driven virtual forest, U1-U16 partitioning, and safe dataset switching."""

from pathlib import Path
from app.api.dependencies import dataset_service, regional_intelligence_service
from app.services.regional_intelligence_service import get_unit_bounds, get_unit_id


def test_two_distinct_datasets_and_safe_switching():
    # 1. Register real Fireline_Training_Dataset_v2
    ds1_path = Path(__file__).resolve().parents[2] / "Fireline_Training_Dataset_v2"
    ds1 = dataset_service.register_directory(ds1_path)
    ctx1 = dataset_service.build_scenario_context(
        dataset_id=ds1.dataset_id, scenario_id="S2", event_id="E040"
    )

    assert len(ctx1.static_grids.elevation) == 64
    assert len(ctx1.static_grids.elevation[0]) == 64
    assert len(ctx1.static_grids.vegetation_density) == 64

    # 2. Verify U1-U16 partitioning covers all 4,096 cells without overlap
    counts = {f"U{i}": 0 for i in range(1, 17)}
    for r in range(64):
        for c in range(64):
            uid = get_unit_id(r, c)
            counts[uid] += 1
            r0, r1, c0, c1 = get_unit_bounds(uid)
            assert r0 <= r < r1 and c0 <= c < c1
    assert len(counts) == 16
    assert all(v == 256 for v in counts.values())

    # 3. Update regional intelligence with Dataset 1 (E040 has U5 and U10 ignited)
    snap1 = regional_intelligence_service.update_from_simulation(
        fire_grid=ctx1.initial_fire_grid,
        step=0,
        elapsed_minutes=0,
        weather={"wind_speed": 10.0, "wind_direction": 180.0},
    )
    ign1 = {u["unit_id"] for u in snap1["currently_ignited"]}
    assert ign1 == {"U5", "U10"}

    # 4. Controlled second dataset fixture with distinct terrain & fire state (U1 ignited)
    elev2 = [[500.0 + r * 5.0 for c in range(64)] for r in range(64)]
    assert elev2[0][0] != ctx1.static_grids.elevation[0][0]
    fg2 = [[0 for _ in range(64)] for _ in range(64)]
    fg2[2][2] = 1  # U1

    # Safe dataset switch: reset before loading new dataset
    regional_intelligence_service.reset()
    snap2 = regional_intelligence_service.update_from_simulation(
        fire_grid=fg2,
        step=0,
        elapsed_minutes=0,
        weather={"wind_speed": 5.0, "wind_direction": 90.0},
    )
    ign2 = {u["unit_id"] for u in snap2["currently_ignited"]}
    assert ign2 == {"U1"}
    # Stale U5/U10 ignition from Dataset 1 must not persist
    u5 = next(u for u in snap2["units"] if u["unit_id"] == "U5")
    assert u5["active_burning_cells"] == 0
    assert u5["status"] == "Unignited"
