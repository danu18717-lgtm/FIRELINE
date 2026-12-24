"""Phase 19D tests: causal spatial & temporal weather reconstruction."""

import pathlib
import pandas as pd
from app.services.weather_reconstruction_service import (
    compute_wind_toward_target_ms,
    reconstruct_weather_fields,
    uv_to_wind_from_deg,
    wind_from_deg_to_uv,
)


def test_wind_vector_conversion_and_projection():
    # Wind FROM North (0 deg) at 10 m/s blows SOUTH (u=0, v=-10)
    u, v = wind_from_deg_to_uv(10.0, 0.0)
    assert abs(u) < 1e-6 and abs(v - (-10.0)) < 1e-6
    spd, deg = uv_to_wind_from_deg(u, v)
    assert abs(spd - 10.0) < 1e-6 and abs(deg - 0.0) < 1e-6
    # Moving South (dr=+1, dc=0) is aligned with wind blowing South -> +10.0 m/s
    proj = compute_wind_toward_target_ms(u, v, dr=1, dc=0)
    assert abs(proj - 10.0) < 1e-3


def test_causal_weather_reconstruction_on_organizer_dataset():
    root = pathlib.Path(__file__).resolve().parents[2] / "organizer_dataset"
    wp = pd.read_csv(root / "weather_packets.csv")
    sc = str(wp["scenario_id"].iloc[0])

    res_idw = reconstruct_weather_fields(wp, sc, cutoff_step=30, spatial_method="idw")
    assert res_idw["station_count"] > 0
    assert len(res_idw["temp_c_grid"]) == 64 and len(res_idw["temp_c_grid"][0]) == 64
    assert len(res_idw["wind_speed_grid"]) == 64


def test_future_weather_leakage_prevented():
    df = pd.DataFrame([
        {"scenario_id": "S1", "packet_id": "W1", "station_id": "ST1", "event_step": 1, "available_step": 1, "x_m": 1000.0, "y_m": 1000.0, "wind_speed": 36.0, "speed_unit": "km/h", "wind_from_deg": 90.0, "temp_c": 25.0, "humidity_pct": 40.0},
        {"scenario_id": "S1", "packet_id": "W2", "station_id": "ST1", "event_step": 2, "available_step": 10, "wind_speed": 72.0, "speed_unit": "km/h", "wind_from_deg": 90.0, "temp_c": 35.0, "humidity_pct": 20.0, "x_m": 1000.0, "y_m": 1000.0},
    ])
    res = reconstruct_weather_fields(df, "S1", cutoff_step=5, spatial_method="nearest")
    assert abs(res["wind_speed_grid"][0][0] - 10.0) < 0.01  # 36 km/h = 10 m/s, W2 excluded
    assert abs(res["temp_c_grid"][0][0] - 25.0) < 0.01
