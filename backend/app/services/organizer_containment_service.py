"""Phase 19I: Autonomous Multi-Agent Firefighting Resource Allocation, A* Routing & Capacity-Constrained Suppression."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.services.organizer_simulation_service import step_organizer_fire
from app.services.regional_intelligence_service import get_unit_id


@dataclass
class OrganizerResource:
    unit_id: str
    row: int
    col: int
    speed_cells_per_step: float
    remaining_capacity_cells: float
    max_capacity_cells: float
    cooldown_steps: int
    remaining_cooldown: int = 0
    status: str = "Available"
    target: Optional[Tuple[int, int]] = None
    assigned_geo_unit: Optional[str] = None
    route: List[Tuple[int, int]] = field(default_factory=list)
    distance_travelled_cells: float = 0.0
    suppressed_cells: int = 0
    movement_credit: float = 0.0


def plan_astar_route(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    fire_grid: np.ndarray,
) -> Optional[List[Tuple[int, int]]]:
    """8-connected A* route avoiding burning cells (except goal) and diagonal corner-cutting."""
    if start == goal:
        return [start]

    pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}

    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal:
            path: List[Tuple[int, int]] = []
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            path.reverse()
            return path

        cr, cc = cur
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < 64 and 0 <= nc < 64):
                    continue
                if (nr, nc) != goal and fire_grid[nr, nc] == 1:
                    continue
                # Prevent diagonal corner-cutting through burning cells
                if dr != 0 and dc != 0:
                    if fire_grid[cr + dr, cc] == 1 or fire_grid[cr, cc + dc] == 1:
                        continue
                step_cost = 1.4142 if (dr != 0 and dc != 0) else 1.0
                tentative_g = g_score[cur] + step_cost
                if tentative_g < g_score.get((nr, nc), float("inf")):
                    came_from[(nr, nc)] = cur
                    g_score[(nr, nc)] = tentative_g
                    h = math.hypot(goal[0] - nr, goal[1] - nc)
                    heapq.heappush(pq, (tentative_g + h, (nr, nc)))

    return None


def assign_resources(
    resources: List[OrganizerResource],
    fire_grid: np.ndarray,
    unit_scores: Dict[str, float],
    strategy: str = "optimized",
) -> None:
    """Assign available resources to burning cells using none, nearest_greedy, priority_greedy, or optimized (Hungarian)."""
    if strategy == "none":
        return

    burning = [tuple(cell) for cell in np.argwhere(fire_grid == 1).tolist()]
    if not burning:
        return

    avail = [
        r
        for r in resources
        if r.remaining_capacity_cells > 0
        and r.remaining_cooldown == 0
        and r.status in ("Available", "Assigned", "Travelling")
    ]
    if not avail:
        return

    if strategy in ("nearest_greedy", "priority_greedy"):
        used_targets = set()
        for res in avail:
            best_t = None
            best_val = float("inf") if strategy == "nearest_greedy" else -float("inf")
            for br, bc in burning:
                if (br, bc) in used_targets and len(burning) > len(used_targets):
                    continue
                d = math.hypot(br - res.row, bc - res.col)
                if strategy == "nearest_greedy":
                    if d < best_val:
                        best_val, best_t = d, (br, bc)
                else:
                    sc = unit_scores.get(get_unit_id(br, bc), 0.0) - 0.5 * d
                    if sc > best_val:
                        best_val, best_t = sc, (br, bc)
            if best_t is not None:
                route = plan_astar_route((res.row, res.col), best_t, fire_grid)
                if route is not None:
                    res.target = best_t
                    res.assigned_geo_unit = get_unit_id(best_t[0], best_t[1])
                    res.route = route
                    res.status = "Travelling"
                    used_targets.add(best_t)
        return

    # Optimized: Hungarian algorithm over cost matrix (travel_time - priority_bonus + hysteresis)
    max_prio = max([1.0] + list(unit_scores.values()))
    cost = np.full((len(avail), len(burning)), 1e6, dtype=float)
    for i, res in enumerate(avail):
        for j, (br, bc) in enumerate(burning):
            d = math.hypot(br - res.row, bc - res.col)
            travel_steps = d / max(0.1, res.speed_cells_per_step)
            prio = unit_scores.get(get_unit_id(br, bc), 0.0)
            hysteresis = -2.0 if res.target == (br, bc) else 0.0
            if strategy == "improved_optimized":
                # Distance-dominant normalized objective
                norm_prio = prio / max_prio
                cost[i, j] = (
                    travel_steps
                    - 1.5 * norm_prio
                    + (-1.0 if res.target == (br, bc) else 0.0)
                )
            else:
                cost[i, j] = travel_steps - 0.15 * prio + hysteresis

    row_ind, col_ind = linear_sum_assignment(cost)
    for i, j in zip(row_ind, col_ind):
        res = avail[i]
        tgt = burning[j]
        route = plan_astar_route((res.row, res.col), tgt, fire_grid)
        if route is not None:
            res.target = tgt
            res.assigned_geo_unit = get_unit_id(tgt[0], tgt[1])
            res.route = route
            res.status = "Travelling"
        else:
            res.status = "Unable to reach target"


def step_organizer_containment(
    resources: List[OrganizerResource],
    fire_grid: np.ndarray,
    elevation_grid: np.ndarray,
    fuel_grid: np.ndarray,
    moisture_grid: np.ndarray,
    wind_u_grid: np.ndarray,
    wind_v_grid: np.ndarray,
    rng: np.random.Generator,
    unit_scores: Dict[str, float],
    strategy: str = "optimized",
    mode: str = "physics_only",
    planned: bool = False,
    suppressed=None,
) -> np.ndarray:
    """Execute one 10-minute autonomous containment + physics fire step."""
    for res in resources:
        if res.target is not None and (
            strategy == "none" or fire_grid[res.target] != 1
        ):
            res.target = None
            res.assigned_geo_unit = None
            res.route = []
            if res.status == "Travelling":
                res.status = "Available"
        if res.remaining_capacity_cells <= 0:
            res.status = "Capacity exhausted"
        elif res.remaining_cooldown > 0:
            res.remaining_cooldown -= 1
            res.status = "Cooling down" if res.remaining_cooldown > 0 else "Available"

    if not planned:
        assign_resources(resources, fire_grid, unit_scores, strategy=strategy)

    fg = fire_grid.copy()
    for res in resources:
        if (
            strategy == "none"
            or res.remaining_capacity_cells <= 0
            or res.remaining_cooldown > 0
            or res.target is None
        ):
            continue
        # Move along route within speed_cells_per_step
        steps_budget = (
            res.speed_cells_per_step + res.movement_credit
            if planned
            else int(max(1, round(res.speed_cells_per_step)))
        )
        res.movement_credit = 0
        while len(res.route) > 1 and steps_budget > 0:
            nxt = res.route[1]
            d = math.hypot(nxt[0] - res.row, nxt[1] - res.col)
            if planned and d > steps_budget + 1e-9:
                res.movement_credit = steps_budget
                break
            res.row, res.col = nxt
            res.distance_travelled_cells += d
            res.route.pop(0)
            steps_budget -= d if planned else 1

        # Suppress if arrived at target
        if (res.row, res.col) == res.target and fg[res.target[0], res.target[1]] == 1:
            fg[res.target[0], res.target[1]] = 2  # extinguished
            res.remaining_capacity_cells = max(0.0, res.remaining_capacity_cells - 1.0)
            res.suppressed_cells += 1
            if suppressed is not None:
                suppressed.add(res.target)
            res.remaining_cooldown = res.cooldown_steps
            res.status = (
                "Capacity exhausted"
                if res.remaining_capacity_cells <= 0
                else ("Cooling down" if res.remaining_cooldown > 0 else "Available")
            )
            res.target = None
            res.assigned_geo_unit = None
            res.route = []

    return step_organizer_fire(
        fg,
        elevation_grid,
        fuel_grid,
        moisture_grid,
        wind_u_grid,
        wind_v_grid,
        rng,
        mode=mode,
        agg_method="noisy_or",
    )


def reachable_targets(resources, fire, water):
    """Compute shortest surface routes. Burning cells can be endpoints, never transit."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    ready = [
        r
        for r in resources
        if r.remaining_capacity_cells >= 1
        and r.remaining_cooldown == 0
        and r.speed_cells_per_step > 0
    ]
    if not ready or not (fire == 1).any():
        return {}
    rows, cols = np.indices(fire.shape)
    blocked = (fire == 1) | (water == 1)
    starts = []
    ends = []
    weights = []
    for dr, dc in (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ):
        y, x = rows + dr, cols + dc
        ok = (~blocked) & (y >= 0) & (x >= 0) & (y < 64) & (x < 64)
        ok &= np.roll(water, (-dr, -dc), (0, 1)) != 1
        if dr and dc:
            ok &= ~np.roll(blocked, -dr, 0) & ~np.roll(blocked, -dc, 1)
        starts.append((rows * 64 + cols)[ok])
        ends.append((y * 64 + x)[ok])
        weights.append(np.full(int(ok.sum()), math.hypot(dr, dc)))
    graph = csr_matrix(
        (np.concatenate(weights), (np.concatenate(starts), np.concatenate(ends))),
        shape=(4096, 4096),
    )
    dist, prev = dijkstra(
        graph, indices=[r.row * 64 + r.col for r in ready], return_predecessors=True
    )
    return {r.unit_id: (d, p) for r, d, p in zip(ready, dist, prev)}


def plan_dispatch(resources, fire, routes, scores, strategy, *, reach=None):
    """Choose unique reachable suppression targets. Return advice even when dispatch is off."""
    targets = np.flatnonzero(fire.ravel() == 1)
    available = [r for r in resources if r.unit_id in routes]
    advice = {}
    for r in resources:
        r.route = []
        r.target = None
        r.assigned_geo_unit = None
        r.status = (
            "Capacity exhausted"
            if r.remaining_capacity_cells < 1
            else "Cooling down"
            if r.remaining_cooldown
            else "Unavailable"
            if r.speed_cells_per_step <= 0
            else "Available"
        )
    if not available or not len(targets):
        return advice
    zones = [get_unit_id(*divmod(int(t), 64)) for t in targets]
    priority = np.array([scores[z] for z in zones])
    distance = np.array([routes[r.unit_id][0][targets] for r in available])
    travel = (
        np.maximum(
            0, distance - np.array([r.movement_credit for r in available])[:, None]
        )
        / np.array([r.speed_cells_per_step for r in available])[:, None]
    )
    if strategy == "nearest_greedy":
        cost = distance.copy()
    elif strategy == "priority_greedy":
        cost = travel - priority
    else:
        capacity = np.array(
            [
                min(1, r.remaining_capacity_cells / max(1, r.max_capacity_cells))
                for r in available
            ]
        )[:, None]
        cost = travel - 4 * (priority / max(1, priority.max())) * (1 + capacity)
        if strategy == "frontline":
            # Prefer nearby burning cells next to the forecast front. No action
            # is taken on unburned cells. Keep priority and remaining capacity.
            from scipy.ndimage import convolve
            exposure = convolve(np.asarray(reach, dtype=float), np.ones((3,3)),
                                mode="constant").ravel()[targets]
            front = exposure / max(1, exposure.max())
            urgency = .55 * front + .45 * priority / max(1, priority.max())
            cost = travel - 2 * urgency * (1 + capacity) / (1 + travel)
    if strategy in ("none", "improved_optimized", "frontline"):
        pairs = zip(*linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9)))
    else:
        pairs = []
        for i, row in enumerate(cost):
            j = int(row.argmin())
            if np.isfinite(row[j]):
                pairs.append((i, j))
                cost[i + 1 :, j] = np.inf
    for i, j in pairs:
        if not np.isfinite(distance[i, j]):
            continue
        r = available[i]
        cell = int(targets[j])
        path = [divmod(cell, 64)]
        prev = routes[r.unit_id][1]
        while cell != r.row * 64 + r.col:
            cell = int(prev[cell])
            path.append(divmod(cell, 64))
        advice[r.unit_id] = dict(
            zone=zones[j],
            target=path[0],
            eta_min=int(math.ceil(travel[i, j]) * 10),
            intervention="Suppress active fire",
        )
        if strategy == "frontline":
            advice[r.unit_id]["intervention"] = (
                f"Suppress active front · {priority[j]:.1f} regional points · "
                f"{exposure[j] / 3:.1f} adjacent forecast cells at 10 min"
            )
        if strategy != "none":
            r.route = path[::-1]
            r.target = path[0]
            r.assigned_geo_unit = zones[j]
            r.status = "Travelling" if len(path) > 1 else "On target"
    return advice
