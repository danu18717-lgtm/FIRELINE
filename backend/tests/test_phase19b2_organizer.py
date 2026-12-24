"""Phase 19B.2 tests: organizer profile detection, unit normalization, and temporal leakage prevention."""

from app.services.organizer_dataset_service import (
    detect_dataset_profile,
    get_observations_at_cutoff,
    normalize_thermal_value,
    normalize_wind_speed_mps,
)


def test_profile_detection():
    p_org = detect_dataset_profile([
        "calibration_truth.csv",
        "checkpoints.csv",
        "scenario_catalog.csv",
        "sensor_sources.csv",
        "thermal_packets.csv",
        "weather_packets.csv",
    ])
    assert p_org["profile"] == "organizer_observation_packets"

    p_syn = detect_dataset_profile(["static_layers.csv", "fire_events.csv"])
    assert p_syn["profile"] == "operational_synthetic"


def test_unit_normalization():
    assert normalize_thermal_value(75.0, "pct") == 0.75
    assert normalize_thermal_value(0.42, "fraction") == 0.42
    assert normalize_wind_speed_mps(36.0, "km/h") == 10.0
    assert normalize_wind_speed_mps(10.0, "m/s") == 10.0


def test_temporal_leakage_prevention():
    thermal = [
        {"packet_id": "T1", "event_step": 2, "available_step": 2},
        {"packet_id": "T2", "event_step": 2, "available_step": 5},  # delayed past cutoff 3
        {"packet_id": "T3", "event_step": 4, "available_step": 4},  # future event
    ]
    weather = [
        {"packet_id": "W1", "event_step": 3, "available_step": 3},
        {"packet_id": "W2", "event_step": 3, "available_step": 4},  # delayed past cutoff 3
    ]
    obs = get_observations_at_cutoff(thermal, weather, cutoff_step=3)
    assert [p["packet_id"] for p in obs["thermal_packets"]] == ["T1"]
    assert [p["packet_id"] for p in obs["weather_packets"]] == ["W1"]


def test_actual_organizer_dataset_integration():
    import pathlib
    import pandas as pd
    from app.services.regional_intelligence_service import get_unit_id

    root = pathlib.Path(__file__).resolve().parents[2] / "organizer_dataset"
    csv_files = [p.name for p in root.rglob("*.csv")]
    prof = detect_dataset_profile(csv_files)
    assert prof["profile"] == "organizer_observation_packets"

    tp = pd.read_csv(next(root.rglob("thermal_packets.csv"))).head(500).to_dict("records")
    wp = pd.read_csv(next(root.rglob("weather_packets.csv"))).head(200).to_dict("records")

    obs = get_observations_at_cutoff(tp, wp, cutoff_step=5)
    assert all(p["event_step"] <= 5 and p["available_step"] <= 5 for p in obs["thermal_packets"])
    assert all(p["event_step"] <= 5 and p["available_step"] <= 5 for p in obs["weather_packets"])

    for p in obs["thermal_packets"][:50]:
        if pd.notna(p.get("thermal_value")):
            norm = normalize_thermal_value(float(p["thermal_value"]), str(p.get("thermal_unit", "fraction")))
            assert 0.0 <= norm <= 1.0

    # Verify C0000..C4095 -> U1..U16 (256 cells each)
    counts = {f"U{i}": 0 for i in range(1, 17)}
    for idx in range(4096):
        r, c = divmod(idx, 64)
        counts[get_unit_id(r, c)] += 1
    assert all(v == 256 for v in counts.values())


def test_organizer_core_reference_loaders():
    import pathlib
    from app.services.organizer_dataset_service import (
        inspect_historical_transitions,
        load_organizer_resources,
        load_organizer_terrain,
        load_organizer_weather,
    )

    core = pathlib.Path(__file__).resolve().parents[2] / "organizer_dataset" / "core_reference"
    terr = load_organizer_terrain(core / "terrain.csv")
    assert terr["unique_cells"] == 4096
    assert terr["duplicates_removed"] == 90
    assert terr["imputed_moisture_count"] == 130
    assert len(terr["elevation_grid"]) == 64 and len(terr["elevation_grid"][0]) == 64

    w = load_organizer_weather(core / "weather.csv")
    assert w["dedup_rows"] == 1571 - 35

    res = load_organizer_resources(core / "resources.csv")
    assert len(res) == 6
    assert all(u["capacity_unit"] == "cells" for u in res)

    ht = inspect_historical_transitions(core / "historical_transitions.csv")
    assert ht["raw_rows"] == 12120
    assert ht["duplicates"] == 120
