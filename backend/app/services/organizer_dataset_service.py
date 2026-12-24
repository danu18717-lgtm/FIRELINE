"""Profile B (Official Organizer Dataset) detection, normalization, and temporal leakage prevention."""

from __future__ import annotations

from typing import Any, Dict, List, Set

ORGANIZER_REQUIRED_FILES: Set[str] = {
    "calibration_truth.csv",
    "checkpoints.csv",
    "scenario_catalog.csv",
    "sensor_sources.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
}


def detect_dataset_profile(filenames: List[str]) -> Dict[str, Any]:
    """Detect whether a dataset matches Profile A (synthetic) or Profile B (organizer)."""
    names = {f.split("/")[-1].split("\\")[-1].lower() for f in filenames}
    if ORGANIZER_REQUIRED_FILES.issubset(names):
        return {
            "profile": "organizer_observation_packets",
            "label": "Profile B — Official Organizer Dataset",
            "supported_capabilities": [
                "observation_spatial_environment",
                "temporal_cutoff_retrieval",
                "checkpoint_evaluation",
            ],
            "unsupported_capabilities": [
                "synthetic_terrain_simulation",
                "historical_v8_1000m",
            ],
        }
    return {
        "profile": "operational_synthetic",
        "label": "Profile A — Operational Synthetic Dataset",
        "supported_capabilities": [
            "terrain_visualization",
            "operational_ignition_prediction",
            "operational_propagation_prediction",
            "physics_simulation",
            "resource_coordination",
        ],
        "unsupported_capabilities": ["historical_v8_1000m"],
    }


def normalize_thermal_value(value: float, unit: str) -> float:
    """Normalize thermal percentage [0..100] or fraction [0..1] to [0..1]."""
    u = (unit or "").strip().lower()
    if u in ("pct", "percent", "%", "percentage"):
        return max(0.0, min(1.0, float(value) / 100.0))
    return max(0.0, min(1.0, float(value)))


def normalize_wind_speed_mps(value: float, unit: str) -> float:
    """Convert wind speed from km/h, mph, or knots to m/s."""
    u = (unit or "m/s").strip().lower()
    v = float(value)
    if u in ("km/h", "kmh", "kph"):
        return round(v / 3.6, 4)
    if u in ("kt", "kts", "knots", "knot"):
        return round(v * 0.514444, 4)
    if u in ("mph",):
        return round(v * 0.44704, 4)
    return round(v, 4)


def get_observations_at_cutoff(
    thermal_packets: List[Dict[str, Any]],
    weather_packets: List[Dict[str, Any]],
    cutoff_step: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return only observations where event_step <= cutoff_step AND available_step <= cutoff_step."""
    valid_thermal = [
        p
        for p in thermal_packets
        if int(p.get("event_step", 999999)) <= cutoff_step
        and int(p.get("available_step", 999999)) <= cutoff_step
    ]
    valid_weather = [
        p
        for p in weather_packets
        if int(p.get("event_step", 999999)) <= cutoff_step
        and int(p.get("available_step", 999999)) <= cutoff_step
    ]
    return {
        "cutoff_step": cutoff_step,
        "thermal_packets": valid_thermal,
        "weather_packets": valid_weather,
    }


import math
from pathlib import Path
import numpy as np
import pandas as pd

ORGANIZER_CORE_FILES: Set[str] = {
    "terrain.csv",
    "weather.csv",
    "resources.csv",
    "historical_transitions.csv",
}


def load_organizer_terrain(terrain_csv_path: Path) -> Dict[str, Any]:
    """Load, deduplicate, normalize, and impute core_reference/terrain.csv into 64x64 grids."""
    df = pd.read_csv(terrain_csv_path)
    raw_rows = len(df)
    df = df.drop_duplicates(subset=["cell_id"], keep="first").copy()
    dedup_rows = len(df)

    # Normalize elevation to metres
    elev_vals = df["elevation"].astype(float).copy()
    if "elevation_unit" in df.columns:
        ft_mask = df["elevation_unit"].astype(str).str.lower().isin(["ft", "feet"])
        elev_vals.loc[ft_mask] = elev_vals.loc[ft_mask] * 0.3048
    df["elevation_m"] = elev_vals

    # Identify invalid fuel_density sentinels (<0 or >1)
    invalid_fuel = int(((df["fuel_density"] < 0) | (df["fuel_density"] > 1) | df["fuel_density"].isna()).sum())
    df["fuel_density_clean"] = df["fuel_density"].clip(lower=0.0, upper=1.0).fillna(0.0)

    # Impute missing fuel_moisture by land_cover median, then global median
    moist_missing_mask = df["fuel_moisture"].isna()
    missing_moist_count = int(moist_missing_mask.sum())
    lc_medians = df.groupby("land_cover")["fuel_moisture"].median()
    global_med = float(df["fuel_moisture"].median()) if not df["fuel_moisture"].dropna().empty else 25.0
    df["fuel_moisture_clean"] = df["fuel_moisture"]
    for lc, med in lc_medians.items():
        mask = moist_missing_mask & (df["land_cover"] == lc)
        df.loc[mask, "fuel_moisture_clean"] = med if pd.notna(med) else global_med
    df["fuel_moisture_clean"] = df["fuel_moisture_clean"].fillna(global_med)

    elev_grid = np.zeros((64, 64), dtype=float)
    veg_grid = np.zeros((64, 64), dtype=float)
    moist_grid = np.zeros((64, 64), dtype=float)
    imputation_mask = np.zeros((64, 64), dtype=bool)
    land_cover_grid = [["unknown" for _ in range(64)] for _ in range(64)]

    for _, row in df.iterrows():
        cid = str(row["cell_id"])
        idx = int(cid[1:]) if cid.startswith("C") else int(cid)
        r, c = divmod(idx, 64)
        elev_grid[r, c] = float(row["elevation_m"])
        veg_grid[r, c] = float(row["fuel_density_clean"])
        moist_grid[r, c] = float(row["fuel_moisture_clean"])
        imputation_mask[r, c] = bool(pd.isna(row["fuel_moisture"]))
        land_cover_grid[r][c] = str(row.get("land_cover", "unknown"))

    return {
        "raw_rows": raw_rows,
        "unique_cells": dedup_rows,
        "duplicates_removed": raw_rows - dedup_rows,
        "invalid_fuel_density_count": invalid_fuel,
        "imputed_moisture_count": missing_moist_count,
        "elevation_grid": elev_grid.tolist(),
        "vegetation_grid": veg_grid.tolist(),
        "moisture_grid": moist_grid.tolist(),
        "imputation_mask": imputation_mask.tolist(),
        "land_cover_grid": land_cover_grid,
    }


def load_organizer_weather(weather_csv_path: Path) -> Dict[str, Any]:
    """Load, deduplicate, normalize wind speed, and compute wind vector components."""
    df = pd.read_csv(weather_csv_path)
    raw_rows = len(df)
    df = df.drop_duplicates().copy()
    df["wind_speed_mps"] = [
        normalize_wind_speed_mps(v, u) if pd.notna(v) else None
        for v, u in zip(df["wind_speed"], df["speed_unit"])
    ]
    u_vec, v_vec = [], []
    for spd, deg in zip(df["wind_speed_mps"], df["wind_from_deg"]):
        if spd is not None and pd.notna(deg):
            rad = math.radians(float(deg))
            u_vec.append(round(-spd * math.sin(rad), 4))
            v_vec.append(round(-spd * math.cos(rad), 4))
        else:
            u_vec.append(None)
            v_vec.append(None)
    df["wind_u_mps"] = u_vec
    df["wind_v_mps"] = v_vec
    return {
        "raw_rows": raw_rows,
        "dedup_rows": len(df),
        "stations": int(df["station_id"].nunique()),
        "hours": int(df["hour"].nunique()),
    }


def load_organizer_resources(resources_csv_path: Path) -> List[Dict[str, Any]]:
    """Load firefighting resources from core_reference/resources.csv (capacity in cells)."""
    df = pd.read_csv(resources_csv_path)
    units: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        cid = str(row["start_cell"])
        idx = int(cid[1:]) if cid.startswith("C") else int(cid)
        r, c = divmod(idx, 64)
        units.append({
            "unit_id": str(row["unit_id"]),
            "start_cell": cid,
            "row": r,
            "col": c,
            "speed_m_per_min": float(row["speed_m_per_min"]),
            "speed_cells_per_step": round(float(row["speed_m_per_min"]) * 10.0 / 100.0, 2),
            "capacity_cells": float(row["capacity_cells"]),
            "capacity_unit": "cells",
            "cooldown_min": float(row["cooldown_min"]),
            "cooldown_steps": int(round(float(row["cooldown_min"]) / 10.0)),
        })
    return units


def inspect_historical_transitions(transitions_csv_path: Path) -> Dict[str, Any]:
    """Inspect core_reference/historical_transitions.csv for ML training readiness."""
    df = pd.read_csv(transitions_csv_path)
    return {
        "raw_rows": len(df),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "scenarios": int(df["scenario_id"].nunique()),
        "class_distribution": {str(k): int(v) for k, v in df["ignited_next_step"].value_counts().items()},
    }
