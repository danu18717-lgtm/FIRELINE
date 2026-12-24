import numpy as np
import pandas as pd

REQUIRED_BASE_COLS = [
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "base_moisture_pct",
    "dist_to_road_m",
    "dist_to_settlement_m",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_ms",
    "dead_fuel_moisture_pct",
    "wind_direction_from_deg",
    "aspect_deg",
]

REQUIRED_IGNITION_COLS = REQUIRED_BASE_COLS + ["lightning_flag", "human_access_index"]
REQUIRED_SPREAD_COLS = REQUIRED_BASE_COLS + [
    "canopy_cover",
    "fuel_load_kg_m2",
    "burning_neighbors",
    "precipitation_mm_10min",
]


def feature_engineering(df: pd.DataFrame, is_spread: bool = False) -> pd.DataFrame:
    """Transform input dataframe into exact model feature matrix. Raises ValueError on missing features."""
    required = REQUIRED_SPREAD_COLS if is_spread else REQUIRED_IGNITION_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features for {'spread' if is_spread else 'ignition'}: {missing}")

    if df[required].isna().any().any():
        nan_cols = [c for c in required if df[c].isna().any()]
        raise ValueError(f"NaN values found in required features: {nan_cols}")

    processed = pd.DataFrame(index=df.index)
    processed["elevation_m"] = df["elevation_m"].astype(float)
    processed["slope_deg"] = df["slope_deg"].astype(float)
    processed["vegetation_density"] = df["vegetation_density"].astype(float)
    processed["base_moisture_pct"] = df["base_moisture_pct"].astype(float)
    processed["dist_to_road_m"] = df["dist_to_road_m"].astype(float)
    processed["dist_to_settlement_m"] = df["dist_to_settlement_m"].astype(float)
    processed["temperature_c"] = df["temperature_c"].astype(float)
    processed["relative_humidity_pct"] = df["relative_humidity_pct"].astype(float)
    processed["wind_speed_ms"] = df["wind_speed_ms"].astype(float)
    processed["dead_fuel_moisture_pct"] = df["dead_fuel_moisture_pct"].astype(float)

    processed["wind_dir_sin"] = np.sin(np.radians(df["wind_direction_from_deg"].astype(float)))
    processed["wind_dir_cos"] = np.cos(np.radians(df["wind_direction_from_deg"].astype(float)))
    processed["aspect_sin"] = np.sin(np.radians(df["aspect_deg"].astype(float)))
    processed["aspect_cos"] = np.cos(np.radians(df["aspect_deg"].astype(float)))

    if is_spread:
        processed["canopy_cover"] = df["canopy_cover"].astype(float)
        processed["fuel_load_kg_m2"] = df["fuel_load_kg_m2"].astype(float)
        processed["burning_neighbors"] = df["burning_neighbors"].astype(float)
        processed["precipitation_mm_10min"] = df["precipitation_mm_10min"].astype(float)
        wind_to = (df["wind_direction_from_deg"].astype(float) + 180.0) % 360.0
        angle_diff = np.radians(df["aspect_deg"].astype(float) - wind_to)
        processed["wind_alignment_cos"] = np.cos(angle_diff)
    else:
        processed["lightning_flag"] = df["lightning_flag"].astype(float)
        processed["human_access_index"] = df["human_access_index"].astype(float)

    return processed
