"""Paired command runs. No registration or mutation of live sessions."""
from copy import deepcopy
from threading import BoundedSemaphore

import numpy as np
from fastapi import HTTPException

from . import command

slots = BoundedSemaphore(1)
METHODS = ("none", "nearest_greedy", "priority_greedy", "improved_optimized", "frontline")


def compare(record, request):
    seed = request.get("seed", 42)
    steps = request.get("steps", 6)
    if type(seed) is not int or not 0 <= seed < 2**32 or type(steps) is not int or steps not in (3,6,18,36,72):
        raise ValueError("Choose a valid seed and 30, 60, 180, 360 or 720 minutes.")
    if not slots.acquire(blocking=False):
        raise HTTPException(409, "A comparison is running. Wait for this seed to finish.")
    try:
        base = command.initial_state(record, dict(request, strategy="none"))
        if not base.get("mode") or not base["resources"]:
            raise ValueError("Select a supported engine and a dataset with dispatchable crews.")
        base["benchmark"] = True
        base["rng"] = np.random.default_rng(seed)
        command.snapshot(base)
        return [trial(base, method, steps, seed) for method in METHODS]
    finally:
        slots.release()


def trial(base, strategy, steps, seed):
    s = deepcopy(base)
    s["strategy"] = strategy
    command.allocate(s)
    series = []
    contained = None
    for t in range(steps + 1):
        fire = s["fire"]
        active = int((fire == 1).sum())
        affected = int((fire > 0).sum())
        series.append(affected)
        if not active:
            contained = t * 10
            series.extend([affected] * (steps - t))
            break
        if t == steps:
            break
        if t and strategy != "none":
            command.snapshot(s)
        command.tick(s)
    crews = s["resources"]
    return dict(strategy=strategy, seed=seed, affected=affected, active=active,
                burned_out=affected-active-len(s["suppressed"]), series=series,
                suppressed=len(s["suppressed"]), contained=contained,
                capacity=sum(r.max_capacity_cells-r.remaining_capacity_cells for r in crews),
                travel_m=round(sum(r.distance_travelled_cells for r in crews)*100,1))
