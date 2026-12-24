"""Fireline stochastic 8-neighbour cellular automaton simulation package."""

from .data_loader import (
    DEMO_SCENARIOS,
    load_static_layers,
    load_weather_scenario,
    make_demo_terrain,
    make_demo_weather,
    make_flat_static,
)
from .runner import EnsembleSummary, RunResult, run_ensemble, run_simulation
from .spread import (
    compute_spread_probability,
    make_initial_state,
    step,
    wind_factor_for_direction,
)
from .types import (
    CELL_AREA_HA,
    CELL_SIZE_M,
    GRID_SIZE,
    STEP_MINUTES,
    CellState,
    SimParams,
    SimState,
    StaticLayers,
    StepInfo,
    SuppressionAction,
    WeatherStep,
    cell_id_to_row_col,
    row_col_to_cell_id,
)

__all__ = [
    "CELL_AREA_HA",
    "CELL_SIZE_M",
    "DEMO_SCENARIOS",
    "GRID_SIZE",
    "STEP_MINUTES",
    "CellState",
    "EnsembleSummary",
    "RunResult",
    "SimParams",
    "SimState",
    "StaticLayers",
    "StepInfo",
    "SuppressionAction",
    "WeatherStep",
    "cell_id_to_row_col",
    "compute_spread_probability",
    "load_static_layers",
    "load_weather_scenario",
    "make_demo_terrain",
    "make_demo_weather",
    "make_flat_static",
    "make_initial_state",
    "row_col_to_cell_id",
    "run_ensemble",
    "run_simulation",
    "step",
    "wind_factor_for_direction",
]
