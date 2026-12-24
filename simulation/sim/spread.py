"""Pure, NumPy-vectorised 8-neighbour stochastic wildfire CA spread model.

Order of operations inside `step()` (strictly deterministic given `rng`):
1. Compute per-neighbour spread probabilities from every BURNING cell i to every
   UNBURNED neighbour j using:
       p_i = base_rate * fuel_j * veg_j * moisture_j * wind_ij * slope_ij * dist_ij * rain
2. Combine independent neighbour ignitions: P(ignite_j) = 1 - prod_i (1 - p_i).
3. Sample ignitions with the provided `np.random.Generator`.
4. Advance burn_age of previously BURNING cells; transition to BURNT once
   burn_age >= params.burn_duration_steps.
5. Optionally update moisture from weather (if params.update_moisture is True).
6. Apply suppression `actions` (extinguish, firebreak, wet) AFTER spread/burnout.

Never mutates input arrays.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .types import (
    CELL_AREA_HA,
    CellState,
    SimParams,
    SimState,
    StaticLayers,
    StepInfo,
    SuppressionAction,
    WeatherStep,
)

# 8-neighbour offsets (drow, dcol) where row 0 is north (+drow is south, +dcol is east).
# Each tuple defines a direction FROM source cell i TO target cell j.
_NEIGHBORS: tuple[tuple[int, int, bool], ...] = (
    (-1, 0, False),   # N
    (-1, 1, True),    # NE
    (0, 1, False),    # E
    (1, 1, True),     # SE
    (1, 0, False),    # S
    (1, -1, True),    # SW
    (0, -1, False),   # W
    (-1, -1, True),   # NW
)


def _direction_unit_vector(drow: int, dcol: int) -> tuple[float, float]:
    """Return unit vector in (east, north) coordinates pointing from i -> j."""
    east = float(dcol)
    north = float(-drow)
    norm = float(np.hypot(east, north))
    return east / norm, north / norm


# Precompute unit vectors in (east, north) for each neighbour direction.
_NEIGHBOR_VECTORS: tuple[tuple[float, float], ...] = tuple(
    _direction_unit_vector(dr, dc) for dr, dc, _ in _NEIGHBORS
)


def make_initial_state(
    static: StaticLayers,
    ignition_cells: list[tuple[int, int]] | np.ndarray,
) -> SimState:
    """Create a fresh SimState with the given (row, col) ignition coordinates."""
    h, w = static.shape
    grid = np.full((h, w), CellState.UNBURNED, dtype=np.int8)
    grid[static.non_fuel_mask] = CellState.NON_FUEL

    burn_age = np.zeros((h, w), dtype=np.int16)
    moisture = static.base_moisture.astype(np.float32, copy=True)

    for r, c in ignition_cells:
        if 0 <= r < h and 0 <= c < w and grid[r, c] != CellState.NON_FUEL:
            grid[r, c] = CellState.BURNING

    return SimState(grid=grid, burn_age=burn_age, moisture=moisture, step_idx=0)


def _shift_source_to_target(arr: np.ndarray, drow: int, dcol: int, fill_value) -> np.ndarray:
    """Return array aligned to target cell j containing value from source cell i = j - (drow, dcol)."""
    h, w = arr.shape
    out = np.full((h, w), fill_value, dtype=arr.dtype)

    src_r_start = max(0, -drow)
    src_r_end = min(h, h - drow)
    src_c_start = max(0, -dcol)
    src_c_end = min(w, w - dcol)

    dst_r_start = max(0, drow)
    dst_r_end = min(h, h + drow)
    dst_c_start = max(0, dcol)
    dst_c_end = min(w, w + dcol)

    out[dst_r_start:dst_r_end, dst_c_start:dst_c_end] = arr[
        src_r_start:src_r_end, src_c_start:src_c_end
    ]
    return out


def wind_factor_for_direction(
    east_ij: float,
    north_ij: float,
    wind_speed_kmh: float,
    wind_dir_from_deg: float,
    params: SimParams,
) -> float:
    """Compute wind multiplier for spread along unit vector (east_ij, north_ij).

    Meteorological convention: wind_dir_from_deg is where wind blows FROM
    (0 = N, 90 = E, 180 = S, 270 = W). Thus wind blows TOWARD (from + 180) % 360.
    """
    if wind_speed_kmh <= 0.0:
        return 1.0

    toward_rad = np.deg2rad((wind_dir_from_deg + 180.0) % 360.0)
    # In (east, north): sin(bearing) is east, cos(bearing) is north.
    wind_east = float(np.sin(toward_rad))
    wind_north = float(np.cos(toward_rad))
    cos_align = east_ij * wind_east + north_ij * wind_north

    if cos_align >= 0.0:
        return float(np.exp(params.wind_coeff * wind_speed_kmh * cos_align))
    return float(np.exp(params.wind_back_coeff * wind_speed_kmh * cos_align))


def compute_spread_probability(
    state: SimState,
    static: StaticLayers,
    weather: WeatherStep,
    params: SimParams,
) -> np.ndarray:
    """Compute per-cell ignition probability P(ignite_j) = 1 - prod_i (1 - p_i).

    Returns a float64 array of shape (H, W) with values in [0, 1].
    Only UNBURNED cells can have nonzero ignition probability.
    """
    grid = state.grid
    burning = grid == CellState.BURNING
    unburned = grid == CellState.UNBURNED

    if not np.any(burning) or not np.any(unburned):
        return np.zeros(grid.shape, dtype=np.float64)

    # Target-cell static & moisture factors.
    moisture_factor = np.maximum(
        params.moisture_floor,
        np.exp(-params.moisture_coeff * np.clip(state.moisture, 0.0, 1.0)),
    )
    rain_factor = float(np.exp(-params.rain_coeff * max(0.0, weather.rain_mm_hr)))

    target_base = (
        params.base_rate
        * np.maximum(0.0, static.fuel_factor)
        * np.clip(static.vegetation_density, 0.0, 1.0)
        * moisture_factor
        * rain_factor
    ).astype(np.float64, copy=False)

    # Accumulate survival probability prod_i (1 - p_i) across the 8 neighbours.
    survival = np.ones(grid.shape, dtype=np.float64)
    elev = static.elevation_m.astype(np.float64, copy=False)

    for (drow, dcol, is_diag), (east_ij, north_ij) in zip(_NEIGHBORS, _NEIGHBOR_VECTORS):
        src_burning = _shift_source_to_target(burning, drow, dcol, False)
        if not np.any(src_burning):
            continue

        dist_m = params.cell_size_m * (np.sqrt(2.0) if is_diag else 1.0)
        dist_factor = (
            params.diagonal_dist_factor if is_diag else params.cardinal_dist_factor
        )
        w_factor = wind_factor_for_direction(
            east_ij,
            north_ij,
            weather.wind_speed_kmh,
            weather.wind_dir_from_deg,
            params,
        )

        # Positive slope means uphill from burning source i to target j.
        src_elev = _shift_source_to_target(elev, drow, dcol, np.nan)
        slope = (elev - src_elev) / dist_m
        slope = np.where(np.isfinite(slope), np.clip(slope, -1.0, 1.0), 0.0)
        slope_factor = np.where(
            slope >= 0.0,
            np.exp(params.slope_coeff * slope),
            np.exp(params.slope_down_coeff * slope),
        )

        p_dir = target_base * w_factor * slope_factor * dist_factor
        p_dir = np.clip(p_dir, params.min_spread_prob, params.max_spread_prob)

        active = src_burning & unburned
        survival = np.where(active, survival * (1.0 - p_dir), survival)

    prob = np.where(unburned, 1.0 - survival, 0.0)
    return np.clip(prob, 0.0, 1.0)


def update_moisture_from_weather(
    moisture: np.ndarray,
    weather: WeatherStep,
    params: SimParams,
) -> np.ndarray:
    """Return updated moisture array given current weather step."""
    if weather.rain_mm_hr > 0.0:
        delta = params.moisture_wet_rate * weather.rain_mm_hr
    else:
        # Warmer and drier air speeds up fuel drying.
        rh_deficit = max(0.0, (100.0 - weather.rh_pct) / 100.0)
        temp_scale = max(0.25, weather.temp_c / 25.0)
        delta = -params.moisture_dry_rate * rh_deficit * temp_scale

    return np.clip(moisture + delta, params.moisture_min, params.moisture_max).astype(
        np.float32
    )


def step(
    state: SimState,
    static: StaticLayers,
    weather: WeatherStep,
    rng: np.random.Generator,
    params: SimParams = SimParams(),
    actions: Optional[SuppressionAction] = None,
) -> tuple[SimState, StepInfo]:
    """Pure simulation transition for one 10-minute step.

    Does not mutate `state`, `static`, or `actions`.
    Fixed order: spread -> burnout -> moisture coupling -> suppression.
    """
    prev_grid = state.grid
    prev_age = state.burn_age

    was_burning = prev_grid == CellState.BURNING
    was_unburned = prev_grid == CellState.UNBURNED

    # 1. Spread probability & stochastic ignition sampling.
    spread_prob = compute_spread_probability(state, static, weather, params)
    draws = rng.random(prev_grid.shape)
    ignited = was_unburned & (draws < spread_prob)

    # 2. Construct next grid & age; advance previously burning cells.
    new_grid = prev_grid.copy()
    new_age = prev_age.copy()

    new_age[was_burning] = new_age[was_burning] + 1
    burnt_out = was_burning & (new_age >= params.burn_duration_steps)
    new_grid[burnt_out] = CellState.BURNT
    new_grid[ignited] = CellState.BURNING
    new_age[ignited] = 0

    # 3. Optional dynamic weather-moisture coupling.
    if params.update_moisture:
        new_moisture = update_moisture_from_weather(state.moisture, weather, params)
    else:
        new_moisture = state.moisture.copy()

    # 4. Suppression actions strictly AFTER spread and burnout.
    extinguished = 0
    firebreaks_built = 0
    if actions is not None:
        if actions.extinguish_mask is not None:
            ext_targets = (new_grid == CellState.BURNING) & actions.extinguish_mask
            extinguished = int(np.count_nonzero(ext_targets))
            new_grid[ext_targets] = CellState.BURNT

        if actions.firebreak_mask is not None:
            fb_targets = (new_grid == CellState.UNBURNED) & actions.firebreak_mask
            firebreaks_built = int(np.count_nonzero(fb_targets))
            new_grid[fb_targets] = CellState.NON_FUEL

        if actions.wet_mask is not None:
            new_moisture = np.clip(
                new_moisture + actions.wet_mask.astype(np.float32, copy=False),
                0.0,
                1.0,
            ).astype(np.float32)

    burning_cells = int(np.count_nonzero(new_grid == CellState.BURNING))
    burned_cells = int(np.count_nonzero(new_grid == CellState.BURNT))
    total_affected = burning_cells + burned_cells

    cell_area_ha = (params.cell_size_m * params.cell_size_m) / 10_000.0
    if params.cell_size_m == 100.0:
        cell_area_ha = CELL_AREA_HA

    next_state = SimState(
        grid=new_grid,
        burn_age=new_age,
        moisture=new_moisture,
        step_idx=state.step_idx + 1,
        extinguished_count=state.extinguished_count + extinguished,
        firebreak_count=state.firebreak_count + firebreaks_built,
    )
    info = StepInfo(
        step_idx=next_state.step_idx,
        newly_ignited=int(np.count_nonzero(ignited)),
        newly_burnt=int(np.count_nonzero(burnt_out)),
        extinguished=extinguished,
        firebreaks_built=firebreaks_built,
        burning_cells=burning_cells,
        burned_cells=burned_cells,
        burned_area_ha=float(total_affected * cell_area_ha),
        is_contained=(burning_cells == 0),
    )
    return next_state, info
