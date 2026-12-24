"""Core data structures and constants for the Fireline 64x64 cellular automaton."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np


GRID_SIZE = 64
CELL_SIZE_M = 100.0
CELL_AREA_HA = (CELL_SIZE_M * CELL_SIZE_M) / 10_000.0  # 1.0 ha per cell
STEP_MINUTES = 10


class CellState(IntEnum):
    """Discrete cell states for the wildfire cellular automaton."""

    UNBURNED = 0
    BURNING = 1
    BURNT = 2
    NON_FUEL = 3


@dataclass(frozen=True)
class WeatherStep:
    """Atmospheric forcing for a single 10-minute simulation step.

    Conventions:
        wind_dir_from_deg: Meteorological direction the wind blows FROM,
            clockwise from north (0 = N, 90 = E, 180 = S, 270 = W).
        wind_speed_kmh: Wind speed in km/h (converted to m/s internally if needed).
        rain_mm_hr: Rainfall rate in mm/hr.
        temp_c: Air temperature in degrees Celsius (optional metadata/moisture hook).
        rh_pct: Relative humidity in percent [0, 100].
    """

    wind_speed_kmh: float = 0.0
    wind_dir_from_deg: float = 0.0
    rain_mm_hr: float = 0.0
    temp_c: float = 25.0
    rh_pct: float = 40.0


@dataclass(frozen=True)
class SimParams:
    """Physical and empirical parameters controlling CA spread and burnout.

    Defaults are tuned for sensible synthetic behaviour on a 100 m / 10 min grid
    and are meant to be calibrated once the organisers' historical burn maps arrive.
    """

    base_rate: float = 0.30
    burn_duration_steps: int = 3
    wind_coeff: float = 0.055          # exponential sensitivity to aligned wind (km/h)
    wind_back_coeff: float = 0.025     # damping for backing (upwind) spread
    slope_coeff: float = 3.5           # exponential sensitivity to positive slope (rise/run)
    slope_down_coeff: float = 1.5      # damping for downhill spread
    moisture_coeff: float = 2.6        # exp(-moisture_coeff * moisture)
    moisture_floor: float = 0.05       # minimum moisture factor at very high moisture
    rain_coeff: float = 0.45           # exp(-rain_coeff * rain_mm_hr)
    diagonal_dist_factor: float = 1.0 / np.sqrt(2.0)
    cardinal_dist_factor: float = 1.0
    min_spread_prob: float = 0.0
    max_spread_prob: float = 0.98
    cell_size_m: float = CELL_SIZE_M
    step_minutes: int = STEP_MINUTES
    update_moisture: bool = False      # optional dynamic weather-moisture coupling hook
    moisture_dry_rate: float = 0.002   # drying per step when no rain (scaled by temp/RH)
    moisture_wet_rate: float = 0.04    # wetting per step per mm/hr of rain
    moisture_min: float = 0.05
    moisture_max: float = 0.95


@dataclass(frozen=True)
class SuppressionAction:
    """Suppression command applied AFTER spread and burnout in each step.

    Coordinates are arrays of (row, col) indices:
        extinguish_mask: Boolean (H, W) mask where burning cells are extinguished to BURNT.
        firebreak_mask: Boolean (H, W) mask where unburned cells are converted to NON_FUEL.
        wet_mask: Optional float (H, W) array of additive moisture delta in [0, 1].
    """

    extinguish_mask: Optional[np.ndarray] = None
    firebreak_mask: Optional[np.ndarray] = None
    wet_mask: Optional[np.ndarray] = None


@dataclass(frozen=True)
class StaticLayers:
    """Static terrain and fuel grids aligned to (H, W), row 0 = north."""

    elevation_m: np.ndarray        # float32 (H, W)
    fuel_factor: np.ndarray        # float32 (H, W), 0 for non-fuel
    vegetation_density: np.ndarray # float32 (H, W), typically [0, 1]
    base_moisture: np.ndarray      # float32 (H, W), typically [0, 1]
    non_fuel_mask: np.ndarray      # bool (H, W), water/road/urban/bare rock
    asset_value: np.ndarray = field(default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation_m.shape


@dataclass(frozen=True)
class SimState:
    """Immutable snapshot of the simulation state at a single timestep."""

    grid: np.ndarray          # int8 (H, W) values in CellState
    burn_age: np.ndarray      # int16 (H, W) steps spent in BURNING state
    moisture: np.ndarray      # float32 (H, W) dynamic fuel moisture [0, 1]
    step_idx: int = 0
    extinguished_count: int = 0
    firebreak_count: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape


@dataclass(frozen=True)
class StepInfo:
    """Summary metrics produced by a single pure step()."""

    step_idx: int
    newly_ignited: int
    newly_burnt: int
    extinguished: int
    firebreaks_built: int
    burning_cells: int
    burned_cells: int
    burned_area_ha: float
    is_contained: bool


def cell_id_to_row_col(cell_id: np.ndarray | int, width: int = GRID_SIZE):
    """Convert cell_id = row * width + col to (row, col)."""
    return divmod(cell_id, width)


def row_col_to_cell_id(row: np.ndarray | int, col: np.ndarray | int, width: int = GRID_SIZE):
    """Convert (row, col) to cell_id = row * width + col."""
    return row * width + col
