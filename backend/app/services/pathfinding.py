"""Terrain-aware A* pathfinding and physical movement for firefighting agents."""

import heapq
import math
from typing import List, Optional, Tuple
import numpy as np
from app.config import settings

SQRT2 = math.sqrt(2.0)


def astar_path(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    fire_grid: np.ndarray,
    non_fuel_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Compute shortest terrain-aware path on 64x64 grid (100m orthogonal, 141.42m diagonal)."""
    if start == goal:
        return [start]

    rows, cols = settings.grid_rows, settings.grid_cols
    open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
    came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: dict[Tuple[int, int], float] = {start: 0.0}

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        cr, cc = current
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                # Ground units avoid active fire unless it is the goal
                if (nr, nc) != goal and fire_grid[nr, nc] == 1:
                    continue
                if non_fuel_mask is not None and (nr, nc) != goal and non_fuel_mask[nr, nc]:
                    continue

                step_cost = SQRT2 if (dr != 0 and dc != 0) else 1.0
                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get((nr, nc), float("inf")):
                    came_from[(nr, nc)] = current
                    g_score[(nr, nc)] = tentative_g
                    h = math.hypot(goal[0] - nr, goal[1] - nc)
                    heapq.heappush(open_heap, (tentative_g + h, (nr, nc)))

    return [start]


def move_agent_step(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    agent_type: str,
    speed_cells_per_step: float,
    fire_grid: np.ndarray,
    non_fuel_mask: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, int], float]:
    """Move agent towards goal within its 10-minute movement budget.

    Returns (new_pos, distance_moved_meters).
    """
    if start == goal or speed_cells_per_step <= 0:
        return start, 0.0

    if "helicopter" in agent_type.lower():
        dist_cells = math.hypot(goal[0] - start[0], goal[1] - start[1])
        if dist_cells <= speed_cells_per_step:
            return goal, dist_cells * settings.cell_size_meters
        ratio = speed_cells_per_step / dist_cells
        nr = int(round(start[0] + (goal[0] - start[0]) * ratio))
        nc = int(round(start[1] + (goal[1] - start[1]) * ratio))
        nr = max(0, min(settings.grid_rows - 1, nr))
        nc = max(0, min(settings.grid_cols - 1, nc))
        moved = math.hypot(nr - start[0], nc - start[1]) * settings.cell_size_meters
        return (nr, nc), moved

    path = astar_path(start, goal, fire_grid, non_fuel_mask=non_fuel_mask)
    if len(path) <= 1:
        return start, 0.0

    budget = speed_cells_per_step
    pos = start
    moved_cells = 0.0
    for nxt in path[1:]:
        step_d = SQRT2 if (nxt[0] != pos[0] and nxt[1] != pos[1]) else 1.0
        if moved_cells + step_d <= budget + 1e-6:
            moved_cells += step_d
            pos = nxt
        else:
            break

    return pos, moved_cells * settings.cell_size_meters
