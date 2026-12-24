"""Phase 19I tests: autonomous multi-agent routing, Hungarian assignment, capacity & cooldown."""

import numpy as np
from app.services.organizer_containment_service import (
    OrganizerResource,
    assign_resources,
    plan_astar_route,
    step_organizer_containment,
)


def test_astar_avoids_burning_cells_and_corner_cutting():
    fg = np.zeros((64, 64), dtype=int)
    fg[10, 11] = 1
    fg[11, 10] = 1
    route = plan_astar_route((10, 10), (11, 11), fg)
    # Corner-cutting (10,10)->(11,11) is blocked by (10,11) and (11,10)
    assert route is not None
    assert len(route) > 2


def test_containment_strategies_and_capacity_cooldown():
    fg = np.zeros((64, 64), dtype=int)
    fg[20, 20] = 1
    elev = np.full((64, 64), 1500.0)
    fuel = np.full((64, 64), 0.7)
    moist = np.full((64, 64), 25.0)
    wu = np.full((64, 64), 2.0)
    wv = np.zeros((64, 64))

    res = [OrganizerResource(unit_id="R1", row=20, col=19, speed_cells_per_step=2.0, remaining_capacity_cells=3.0, max_capacity_cells=3.0, cooldown_steps=1)]
    rng = np.random.default_rng(42)
    fg_next = step_organizer_containment(res, fg, elev, fuel, moist, wu, wv, rng, {"U6": 20.0}, strategy="optimized")
    assert res[0].suppressed_cells == 1
    assert res[0].remaining_capacity_cells == 2.0
    assert res[0].status == "Cooling down"
    assert fg_next[20, 20] == 2
