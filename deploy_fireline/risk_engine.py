import numpy as np
import pandas as pd

try:
    from .feature_engineering import feature_engineering
except ImportError:
    from feature_engineering import feature_engineering


def _validate_spatial_df(static_df: pd.DataFrame, grid_shape=(64, 64)):
    if "row" not in static_df.columns or "col" not in static_df.columns:
        raise ValueError("static_df must contain 'row' and 'col' columns.")
    rows = pd.to_numeric(static_df["row"], errors="coerce")
    cols = pd.to_numeric(static_df["col"], errors="coerce")
    if rows.isna().any() or cols.isna().any():
        raise ValueError("Non-numeric spatial coordinates found.")
    r_int = rows.astype(int).to_numpy()
    c_int = cols.astype(int).to_numpy()
    if (
        (r_int < 0).any()
        or (r_int >= grid_shape[0]).any()
        or (c_int < 0).any()
        or (c_int >= grid_shape[1]).any()
    ):
        raise ValueError("Spatial coordinates out of 64x64 bounds.")
    coords = list(zip(r_int.tolist(), c_int.tolist()))
    if len(coords) != len(set(coords)):
        raise ValueError("Duplicate (row, col) coordinates found.")
    expected = grid_shape[0] * grid_shape[1]
    if len(coords) != expected:
        raise ValueError(f"Incomplete spatial grid: expected {expected} cells, got {len(coords)}.")
    return r_int, c_int


def generate_spatial_risk_maps(
    static_df: pd.DataFrame,
    dynamic_series: dict,
    ignition_model,
    propagation_model,
    fire_grid: np.ndarray | None = None,
):
    """Generate aligned 64x64 ignition, propagation (masked), and heuristic vulnerability maps."""
    grid_shape = (64, 64)
    r_idx, c_idx = _validate_spatial_df(static_df, grid_shape=grid_shape)

    merged_df = static_df.assign(**dynamic_series)
    ign_feats = feature_engineering(merged_df, is_spread=False)
    spr_feats = feature_engineering(merged_df, is_spread=True)

    ign_probs = np.clip(np.asarray(ignition_model.predict_proba(ign_feats)[:, 1], dtype=float), 0.0, 1.0)
    spr_probs = np.clip(np.asarray(propagation_model.predict_proba(spr_feats)[:, 1], dtype=float), 0.0, 1.0)

    if not (np.all(np.isfinite(ign_probs)) and np.all(np.isfinite(spr_probs))):
        raise ValueError("Non-finite probabilities produced by ML models.")

    ignition_map = np.zeros(grid_shape, dtype=float)
    propagation_map = np.zeros(grid_shape, dtype=float)
    asset_map = np.ones(grid_shape, dtype=float)

    # Positional indexing (independent of static_df.index labels or row order)
    ignition_map[r_idx, c_idx] = ign_probs
    propagation_map[r_idx, c_idx] = spr_probs

    if "asset_value" in static_df.columns:
        asset_map[r_idx, c_idx] = pd.to_numeric(static_df["asset_value"], errors="coerce").fillna(1.0).to_numpy()

    # Natural barrier & propagation eligibility masking
    if "is_water" in static_df.columns:
        water_mask = np.zeros(grid_shape, dtype=bool)
        water_mask[r_idx, c_idx] = static_df["is_water"].astype(int).to_numpy() == 1
        ignition_map[water_mask] = 0.0
        propagation_map[water_mask] = 0.0

    if "is_road" in static_df.columns:
        road_mask = np.zeros(grid_shape, dtype=bool)
        road_mask[r_idx, c_idx] = static_df["is_road"].astype(int).to_numpy() == 1
        propagation_map[road_mask] = 0.0

    if "burning_neighbors" in merged_df.columns:
        bn_grid = np.zeros(grid_shape, dtype=float)
        bn_grid[r_idx, c_idx] = pd.to_numeric(merged_df["burning_neighbors"], errors="coerce").fillna(0.0).to_numpy()
        propagation_map[bn_grid <= 0] = 0.0

    if fire_grid is not None:
        # Only unburned (0) cells are eligible for ignition or next-step propagation
        non_unburned = np.asarray(fire_grid) != 0
        ignition_map[non_unburned] = 0.0
        propagation_map[non_unburned] = 0.0

    # Heuristic asset vulnerability score (NOT a calibrated probability)
    vulnerability_map = propagation_map * asset_map

    return ignition_map, propagation_map, vulnerability_map
