"""Phase 19D: Causal Spatial & Temporal Weather Reconstruction for Organizer Dataset."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from app.services.organizer_dataset_service import normalize_wind_speed_mps


def wind_from_deg_to_uv(speed_mps: float, wind_from_deg: float) -> Tuple[float, float]:
    """Convert meteorological wind-from direction (deg) and speed (m/s) to (u, v) velocity components."""
    rad = math.radians(float(wind_from_deg))
    u = -float(speed_mps) * math.sin(rad)
    v = -float(speed_mps) * math.cos(rad)
    return u, v


def uv_to_wind_from_deg(u: float, v: float) -> Tuple[float, float]:
    """Convert (u, v) velocity components back to (speed_mps, wind_from_deg)."""
    speed = math.hypot(u, v)
    if speed < 1e-9:
        return 0.0, 0.0
    deg = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0
    return speed, deg


def compute_wind_toward_target_ms(wind_u: float, wind_v: float, dr: int, dc: int) -> float:
    """Project reconstructed wind vector (u, v) onto unit vector from source to target cell."""
    # In grid coords: +dc is East (+x), +dr is South (-y in standard math, or +y_m)
    norm = math.hypot(dc, dr)
    if norm < 1e-9:
        return 0.0
    ux, uy = dc / norm, -dr / norm
    return round(float(wind_u * ux + wind_v * uy), 4)


def reconstruct_weather_fields(
    weather_packets_df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    temporal_method: str = "latest",
    spatial_method: str = "idw",
    coordinates=None,
) -> Dict[str, Any]:
    """Causally reconstruct 64x64 weather fields at cutoff_step (event_step <= T and available_step <= T)."""
    df = weather_packets_df[
        (weather_packets_df["scenario_id"] == scenario_id)
        & (weather_packets_df["event_step"] <= cutoff_step)
        & (weather_packets_df["available_step"] <= cutoff_step)
    ].copy()
    df = df.drop_duplicates(subset=["packet_id", "station_id", "event_step"], keep="first")

    if df.empty:
        return {
            "scenario_id": scenario_id,
            "cutoff_step": cutoff_step,
            "station_count": 0,
            "mean_obs_age": None,
            "wind_speed_grid": None,
            "wind_dir_deg_grid": None,
            "temp_c_grid": None,
            "humidity_pct_grid": None,
        }

    stations: List[Dict[str, Any]] = []
    for st_id, grp in df.groupby("station_id"):
        grp_s = grp.sort_values(["event_step", "available_step"])
        valid_spd = grp_s[grp_s["wind_speed"].notna() & grp_s["wind_from_deg"].notna()]
        valid_tmp = grp_s[grp_s["temp_c"].notna()]
        valid_hum = grp_s[grp_s["humidity_pct"].notna()]
        if valid_spd.empty:
            continue

        row_spd = valid_spd.iloc[-1]
        spd_mps = normalize_wind_speed_mps(float(row_spd["wind_speed"]), str(row_spd.get("speed_unit", "m/s")))
        u, v = wind_from_deg_to_uv(spd_mps, float(row_spd["wind_from_deg"]))
        stations.append({
            "station_id": str(st_id),
            "x_m": float(row_spd["x_m"]),
            "y_m": float(row_spd["y_m"]),
            "u": u,
            "v": v,
            "temp_c": float(valid_tmp.iloc[-1]["temp_c"]) if not valid_tmp.empty else np.nan,
            "humidity_pct": float(valid_hum.iloc[-1]["humidity_pct"]) if not valid_hum.empty else np.nan,
            "age": float(cutoff_step - int(row_spd["event_step"])),
        })

    if not stations:
        return {
            "scenario_id": scenario_id,
            "cutoff_step": cutoff_step,
            "station_count": 0,
            "mean_obs_age": None,
            "wind_speed_grid": None,
            "wind_dir_deg_grid": None,
            "temp_c_grid": None,
            "humidity_pct_grid": None,
        }

    sx = np.array([s["x_m"] for s in stations])
    sy = np.array([s["y_m"] for s in stations])
    su = np.array([s["u"] for s in stations])
    sv = np.array([s["v"] for s in stations])
    stemp = np.array([s["temp_c"] for s in stations])
    shum = np.array([s["humidity_pct"] for s in stations])

    # 64x64 cell centers in metres (100m resolution)
    cols = np.arange(64) * 100.0 + 50.0
    rows = np.arange(64) * 100.0 + 50.0
    gx, gy = coordinates if coordinates is not None else np.meshgrid(cols, rows)  # (64, 64)

    # Distance from each cell to each station: (64, 64, N)
    dx = gx[:, :, None] - sx[None, None, :]
    dy = gy[:, :, None] - sy[None, None, :]
    dist = np.hypot(dx, dy)

    if spatial_method == "nearest":
        idx = np.argmin(dist, axis=2)
        u_grid = su[idx]
        v_grid = sv[idx]
        temp_grid = stemp[idx]
        hum_grid = shum[idx]
    else:  # idw (power=2)
        w = 1.0 / np.maximum(dist, 1.0) ** 2
        w_sum = w.sum(axis=2)
        u_grid = (w * su[None, None, :]).sum(axis=2) / w_sum
        v_grid = (w * sv[None, None, :]).sum(axis=2) / w_sum
        temp_grid = (w * stemp[None, None, :]).sum(axis=2) / w_sum
        hum_grid = (w * shum[None, None, :]).sum(axis=2) / w_sum

    spd_grid = np.hypot(u_grid, v_grid)
    dir_grid = (np.degrees(np.arctan2(-u_grid, -v_grid)) + 360.0) % 360.0

    return {
        "scenario_id": scenario_id,
        "cutoff_step": cutoff_step,
        "temporal_method": temporal_method,
        "spatial_method": spatial_method,
        "station_count": len(stations),
        "mean_obs_age": round(float(np.mean([s["age"] for s in stations])), 2),
        "wind_speed_grid": np.round(spd_grid, 3).tolist(),
        "wind_dir_deg_grid": np.round(dir_grid, 2).tolist(),
        "wind_u_grid": np.round(u_grid, 3).tolist(),
        "wind_v_grid": np.round(v_grid, 3).tolist(),
        "temp_c_grid": np.round(temp_grid, 2).tolist() if np.isfinite(temp_grid).all() else None,
        "humidity_pct_grid": np.round(hum_grid, 2).tolist() if np.isfinite(hum_grid).all() else None,
    }
