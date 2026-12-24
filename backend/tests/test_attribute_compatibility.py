"""Tests for attribute-driven dataset compatibility (Cases A, B, C)."""

from app.services.attribute_compatibility_service import assess_attribute_compatibility


def test_case_a_complete_organizer_attributes():
    cols = {
        "terrain.csv": ["cell_id", "x_m", "y_m", "elevation", "fuel_density", "fuel_moisture", "land_cover"],
        "weather_packets.csv": ["wind_speed", "wind_from_deg", "temp_c", "humidity_pct"],
        "thermal_packets.csv": ["cell_id", "thermal_value", "event_step", "available_step", "source_id"],
        "resources.csv": ["unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"],
        "historical_transitions.csv": ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "ignited_next_step"],
    }
    res = assess_attribute_compatibility(cols)
    assert all(v["status"] == "Compatible" for v in res["capabilities"].values())
    assert res["ignored_extra_attributes"] == []


def test_case_b_extra_irrelevant_attributes_ignored():
    cols = {
        "any_terrain.csv": ["cell_id", "elevation", "unrelated_col_1", "custom_tag"],
    }
    res = assess_attribute_compatibility(cols)
    assert res["capabilities"]["virtual_forest"]["status"] == "Compatible"
    assert "unrelated_col_1" in res["ignored_extra_attributes"]
    assert "custom_tag" in res["ignored_extra_attributes"]


def test_case_c_missing_attributes_graceful_degradation():
    cols = {
        "partial.csv": ["cell_id", "elevation", "temp_c"],
    }
    res = assess_attribute_compatibility(cols)
    assert res["capabilities"]["virtual_forest"]["status"] == "Compatible"
    assert res["capabilities"]["weather_reconstruction"]["status"] == "Partially compatible"
    assert res["capabilities"]["autonomous_containment"]["status"] == "Unavailable"
    assert len(res["recommendations"]) >= 2
