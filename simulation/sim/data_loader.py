"""Data loading utilities for Fireline CSVs plus a built-in synthetic fallback.

Supports the schema of `fireline_synthetic_dataset.zip`:
- static_layers.csv: 4,096 rows, cell_id = row * 64 + col, row 0 = north
- weather_scenarios.csv: scenario, step, wind_speed_kmh, wind_dir_from_deg, rain_mm_hr, ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .types import GRID_SIZE, StaticLayers, WeatherStep


# Default relative fuel flammability multipliers by categorical fuel type.
DEFAULT_FUEL_MAP: dict[str, float] = {
    "grass": 1.15,
    "shrub": 1.00,
    "forest": 0.90,
    "mixed": 0.95,
    "dense_forest": 1.05,
    "crop": 0.85,
    "water": 0.0,
    "road": 0.0,
    "urban": 0.0,
    "settlement": 0.25,
    "bare": 0.0,
    "rock": 0.0,
    "non_fuel": 0.0,
}


def _find_col(df: pd.DataFrame, candidates: list[str], required: bool = False) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise ValueError(f"Missing required column. Tried {candidates}, found {list(df.columns)}")
    return None


def _to_grid(series: pd.Series, rows: np.ndarray, cols: np.ndarray, grid_size: int, dtype) -> np.ndarray:
    grid = np.zeros((grid_size, grid_size), dtype=dtype)
    grid[rows, cols] = series.to_numpy(dtype=dtype)
    return grid


def load_static_layers(csv_path: str | Path, grid_size: int = GRID_SIZE) -> StaticLayers:
    """Load `static_layers.csv` into aligned (grid_size, grid_size) NumPy arrays."""
    df = pd.read_csv(csv_path)

    row_col = _find_col(df, ["row", "r", "y"])
    col_col = _find_col(df, ["col", "c", "x"])
    cid_col = _find_col(df, ["cell_id", "id"])

    if row_col is not None and col_col is not None:
        rows = df[row_col].to_numpy(dtype=np.int64)
        cols = df[col_col].to_numpy(dtype=np.int64)
    elif cid_col is not None:
        cids = df[cid_col].to_numpy(dtype=np.int64)
        rows = cids // grid_size
        cols = cids % grid_size
    else:
        raise ValueError("static_layers.csv must contain either (row, col) or cell_id.")

    elev_col = _find_col(df, ["elevation", "elevation_m", "elev", "dem"], required=True)
    elevation = _to_grid(df[elev_col].fillna(0.0), rows, cols, grid_size, np.float32)

    veg_col = _find_col(df, ["vegetation", "vegetation_density", "veg_density", "ndvi"])
    if veg_col is not None:
        veg_vals = df[veg_col].fillna(0.0).to_numpy(dtype=np.float32)
        if np.nanmax(veg_vals) > 1.5:
            veg_vals = veg_vals / 100.0
        vegetation = np.zeros((grid_size, grid_size), dtype=np.float32)
        vegetation[rows, cols] = np.clip(veg_vals, 0.0, 1.0)
    else:
        vegetation = np.full((grid_size, grid_size), 0.7, dtype=np.float32)

    moist_col = _find_col(df, ["moisture", "fuel_moisture", "base_moisture"])
    if moist_col is not None:
        m_vals = df[moist_col].fillna(0.25).to_numpy(dtype=np.float32)
        if np.nanmax(m_vals) > 1.5:
            m_vals = m_vals / 100.0
        moisture = np.full((grid_size, grid_size), 0.25, dtype=np.float32)
        moisture[rows, cols] = np.clip(m_vals, 0.0, 1.0)
    else:
        moisture = np.full((grid_size, grid_size), 0.25, dtype=np.float32)

    fuel_col = _find_col(df, ["fuel_factor", "fuel_type", "fuel"])
    fuel_factor = np.full((grid_size, grid_size), 1.0, dtype=np.float32)
    if fuel_col is not None:
        raw_fuel = df[fuel_col]
        if pd.api.types.is_numeric_dtype(raw_fuel):
            fuel_factor[rows, cols] = raw_fuel.fillna(0.0).to_numpy(dtype=np.float32)
        else:
            mapped = (
                raw_fuel.fillna("non_fuel")
                .astype(str)
                .str.strip()
                .str.lower()
                .map(lambda s: DEFAULT_FUEL_MAP.get(s, 0.8))
                .to_numpy(dtype=np.float32)
            )
            fuel_factor[rows, cols] = mapped

    non_fuel = fuel_factor <= 0.0
    for flag_names in (["is_water", "water"], ["is_road", "road"]):
        flag_col = _find_col(df, flag_names)
        if flag_col is not None:
            flag_arr = _to_grid(df[flag_col].fillna(0), rows, cols, grid_size, bool)
            non_fuel = non_fuel | flag_arr

    fuel_factor = np.where(non_fuel, 0.0, fuel_factor).astype(np.float32)

    asset_col = _find_col(df, ["asset_value", "assets", "value"])
    if asset_col is not None:
        asset_value = _to_grid(df[asset_col].fillna(0.0), rows, cols, grid_size, np.float32)
    else:
        asset_value = np.zeros((grid_size, grid_size), dtype=np.float32)

    return StaticLayers(
        elevation_m=elevation,
        fuel_factor=fuel_factor,
        vegetation_density=vegetation,
        base_moisture=moisture,
        non_fuel_mask=non_fuel,
        asset_value=asset_value,
    )


def load_weather_scenario(
    csv_path: str | Path,
    scenario: Optional[str] = None,
) -> list[WeatherStep]:
    """Load one weather scenario from `weather_scenarios.csv` as a list of WeatherStep."""
    df = pd.read_csv(csv_path)
    scen_col = _find_col(df, ["scenario", "scenario_name", "scenario_id"])
    if scen_col is not None and scenario is not None:
        df = df[df[scen_col].astype(str) == str(scenario)].copy()
        if df.empty:
            raise ValueError(f"Scenario {scenario!r} not found in {csv_path}.")
    elif scen_col is not None and scenario is None:
        first_scen = df[scen_col].iloc[0]
        df = df[df[scen_col] == first_scen].copy()

    step_col = _find_col(df, ["step", "timestep", "t"])
    if step_col is not None:
        df = df.sort_values(step_col)

    ws_col = _find_col(df, ["wind_speed", "wind_speed_kmh", "wind_kmh"], required=True)
    wd_col = _find_col(df, ["wind_dir", "wind_dir_from_deg", "wind_direction", "wind_dir_deg"], required=True)
    rain_col = _find_col(df, ["rain", "rain_mm_hr", "rainfall", "precip_mm_hr"])
    temp_col = _find_col(df, ["temp_c", "temperature", "temp"])
    rh_col = _find_col(df, ["rh_pct", "humidity", "rh"])

    steps: list[WeatherStep] = []
    for _, row in df.iterrows():
        steps.append(
            WeatherStep(
                wind_speed_kmh=float(row[ws_col]),
                wind_dir_from_deg=float(row[wd_col]),
                rain_mm_hr=float(row[rain_col]) if rain_col is not None else 0.0,
                temp_c=float(row[temp_col]) if temp_col is not None else 25.0,
                rh_pct=float(row[rh_col]) if rh_col is not None else 40.0,
            )
        )
    return steps


def make_flat_static(
    grid_size: int = GRID_SIZE,
    fuel_factor: float = 1.0,
    vegetation_density: float = 0.85,
    base_moisture: float = 0.15,
) -> StaticLayers:
    """Create a uniform flat landscape for sanity tests and ablation studies."""
    shape = (grid_size, grid_size)
    return StaticLayers(
        elevation_m=np.zeros(shape, dtype=np.float32),
        fuel_factor=np.full(shape, fuel_factor, dtype=np.float32),
        vegetation_density=np.full(shape, vegetation_density, dtype=np.float32),
        base_moisture=np.full(shape, base_moisture, dtype=np.float32),
        non_fuel_mask=np.zeros(shape, dtype=bool),
        asset_value=np.zeros(shape, dtype=np.float32),
    )


def make_demo_terrain(grid_size: int = GRID_SIZE, seed: int = 2026) -> StaticLayers:
    """Built-in synthetic terrain fallback so demos run before CSVs are added."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:grid_size, 0:grid_size]

    # Ridge running SW-NE plus gentle north-facing rise.
    ridge = 220.0 * np.exp(-(((rr - 24) * 0.7 + (cc - 40) * 0.5) ** 2) / 260.0)
    hill = 140.0 * np.exp(-((rr - 18) ** 2 + (cc - 18) ** 2) / 180.0)
    elevation = (800.0 + ridge + hill + rng.normal(0.0, 2.0, size=(grid_size, grid_size))).astype(
        np.float32
    )

    vegetation = np.clip(0.75 + 0.18 * np.sin(rr / 7.0) * np.cos(cc / 8.0), 0.35, 1.0).astype(
        np.float32
    )
    moisture = np.clip(0.18 + 0.08 * np.cos(rr / 9.0) + 0.04 * rng.standard_normal((grid_size, grid_size)), 0.08, 0.45).astype(
        np.float32
    )
    fuel_factor = np.full((grid_size, grid_size), 1.0, dtype=np.float32)

    # River (non-fuel) cutting loosely across the south-east quadrant.
    non_fuel = np.zeros((grid_size, grid_size), dtype=bool)
    river_col = np.clip((48 + 3.0 * np.sin(np.arange(grid_size) / 6.0)).astype(int), 0, grid_size - 1)
    for r in range(grid_size):
        c = river_col[r]
        non_fuel[r, max(0, c - 1) : min(grid_size, c + 1)] = True
    fuel_factor[non_fuel] = 0.0

    # Simple synthetic asset value concentrated near a small settlement in the south-west.
    asset_value = (100.0 * np.exp(-((rr - 50) ** 2 + (cc - 16) ** 2) / 36.0)).astype(np.float32)

    return StaticLayers(
        elevation_m=elevation,
        fuel_factor=fuel_factor,
        vegetation_density=vegetation,
        base_moisture=moisture,
        non_fuel_mask=non_fuel,
        asset_value=asset_value,
    )


def make_demo_weather(scenario: str = "wind_shift", n_steps: int = 144, seed: int = 2026) -> list[WeatherStep]:
    """Built-in synthetic weather scenarios matching the project plan.

    Scenarios: calm, dry_windy, wind_shift, hot_dry_gusty, light_rain.
    """
    rng = np.random.default_rng(seed)
    steps: list[WeatherStep] = []
    for t in range(n_steps):
        if scenario == "calm":
            steps.append(
                WeatherStep(wind_speed_kmh=2.0, wind_dir_from_deg=0.0, temp_c=26.0, rh_pct=45.0)
            )
        elif scenario == "dry_windy":
            steps.append(
                WeatherStep(wind_speed_kmh=18.0, wind_dir_from_deg=270.0, temp_c=33.0, rh_pct=22.0)
            )
        elif scenario == "wind_shift":
            # Blows from West (270 -> toward East) then shifts to North (0 -> toward South) at step 70.
            wd = 270.0 if t < 70 else 0.0
            steps.append(
                WeatherStep(wind_speed_kmh=16.0, wind_dir_from_deg=wd, temp_c=32.0, rh_pct=25.0)
            )
        elif scenario == "hot_dry_gusty":
            # High heat, low humidity, and periodic strong wind gusts.
            gust = 12.0 if (t % 12 in (3, 4, 5)) else 0.0
            ws = max(8.0, 20.0 + gust + float(rng.normal(0.0, 2.0)))
            wd = (240.0 + float(rng.normal(0.0, 12.0))) % 360.0
            steps.append(
                WeatherStep(wind_speed_kmh=ws, wind_dir_from_deg=wd, temp_c=39.0, rh_pct=14.0)
            )
        elif scenario == "light_rain":
            rain = 2.5 if t >= 20 else 0.0
            steps.append(
                WeatherStep(
                    wind_speed_kmh=10.0,
                    wind_dir_from_deg=225.0,
                    rain_mm_hr=rain,
                    temp_c=22.0,
                    rh_pct=78.0,
                )
            )
        else:
            raise ValueError(f"Unknown demo scenario: {scenario!r}")
    return steps


DEMO_SCENARIOS: tuple[str, ...] = (
    "calm",
    "dry_windy",
    "wind_shift",
    "hot_dry_gusty",
    "light_rain",
)
