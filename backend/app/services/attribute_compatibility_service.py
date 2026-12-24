"""Lightweight attribute-driven dataset compatibility layer (Cases A, B, C)."""

from __future__ import annotations

from typing import Any, Dict, List, Set

STANDARD_ATTRIBUTES: Dict[str, Set[str]] = {
    "metadata": {"packet_id","station_id","scenario_id","elevation_unit","speed_unit","quality_hint","cutoff_step","cutoff_minute","burnable","initial_fire","wind_u","wind_v"},
    "spatial": {"cell_id", "row", "col", "x_m", "y_m"},
    "terrain": {"elevation", "elevation_m", "slope_deg", "fuel_density", "vegetation_density", "fuel_moisture", "moisture", "land_cover"},
    "weather": {"temp_c", "temperature_c", "humidity_pct", "relative_humidity_pct", "wind_speed", "wind_speed_ms", "wind_from_deg", "wind_direction_from_deg"},
    "thermal": {"thermal_value", "thermal_unit", "event_step", "available_step", "source_id"},
    "resources": {"unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"},
    "transitions": {"fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "ignited_next_step"},
}

CAPABILITY_REQUIREMENTS: Dict[str, Set[str]] = {
    "virtual_forest": {"cell_id", "elevation"},
    "weather_reconstruction": {"wind_speed", "wind_from_deg", "temp_c", "humidity_pct"},
    "thermal_reconstruction": {"cell_id", "thermal_value", "event_step", "available_step"},
    "propagation_ml": {"fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"},
    "autonomous_containment": {"unit_id", "start_cell", "speed_m_per_min", "capacity_cells"},
}


def assess_attribute_compatibility(columns_by_file: Dict[str, List[str]]) -> Dict[str, Any]:
    """Assess dataset capabilities from extracted attributes regardless of filenames."""
    detected: Set[str] = set()
    for cols in columns_by_file.values():
        detected.update(c.strip() for c in cols)

    all_known = set().union(*STANDARD_ATTRIBUTES.values())
    matched = sorted(detected & all_known)
    ignored_extra = sorted(detected - all_known)

    capabilities: Dict[str, Dict[str, Any]] = {}
    recommendations: List[str] = []

    # Support common aliases
    effective = set(detected)
    if "elevation_m" in effective:
        effective.add("elevation")
    if "temperature_c" in effective:
        effective.add("temp_c")
    if "relative_humidity_pct" in effective:
        effective.add("humidity_pct")
    if "wind_speed_ms" in effective:
        effective.add("wind_speed")
    if "wind_direction_from_deg" in effective:
        effective.add("wind_from_deg")
    if "fuel_moisture" in effective:
        effective.add("moisture")
    if {"row","col"} <= effective or {"x_m","y_m"} <= effective:
        effective.add("cell_id")
    if {"x_m","y_m"} <= effective:
        effective.add("distance_m")
        if "elevation" in effective:
            effective.add("slope_deg")
    if {"wind_u","wind_v"} <= effective or {"wind_speed","wind_from_deg"} <= effective:
        effective.add("wind_toward_target_ms")
    for cap, reqs in CAPABILITY_REQUIREMENTS.items():
        missing = sorted(reqs - effective)
        if not missing:
            status = "Compatible"
        elif len(missing) < len(reqs):
            status = "Partially compatible"
            recommendations.append(f"Provide {missing} to enable full {cap.replace('_', ' ')}.")
        else:
            status = "Unavailable"
            recommendations.append(f"Missing {missing} required for {cap.replace('_', ' ')}.")

        capabilities[cap] = {
            "status": status,
            "missing_required": missing,
        }

    predictive = CAPABILITY_REQUIREMENTS["propagation_ml"]
    completeness = round(100.0 * len(predictive & effective) / len(predictive), 1)
    return {
        "derived_attributes": sorted(effective - detected),
        "detected_count": len(detected),
        "matched_attributes": matched,
        "ignored_extra_attributes": ignored_extra,
        "completeness_pct": completeness,
        "capabilities": capabilities,
        "recommendations": recommendations,
    }
