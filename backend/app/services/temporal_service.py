"""Temporal integration: weather timelines, step lookup, events, and units."""

from typing import Dict, List, Optional
import pandas as pd
from app.config import settings
from app.core.exceptions import DatasetValidationError
from app.schemas.contracts import (
    FireEventSummary,
    FirefightingUnitRecord,
    WeatherInput,
    WeatherStepRecord,
)


class TemporalService:
    """Handles 10-minute step alignment for weather, fire events, and units."""

    def list_scenarios(self, weather_df: pd.DataFrame) -> List[str]:
        if "scenario_id" not in weather_df.columns:
            return ["default"]
        return sorted(weather_df["scenario_id"].dropna().astype(str).unique().tolist())

    def build_weather_timeline(
        self,
        weather_df: pd.DataFrame,
        scenario_id: str,
        column_mapping: Optional[Dict[str, str]] = None,
    ) -> List[WeatherStepRecord]:
        """Extract and sort weather records for a scenario by simulation step."""
        df = weather_df.copy()
        if column_mapping:
            df = df.rename(columns=column_mapping)

        if "scenario_id" in df.columns:
            df = df[df["scenario_id"].astype(str) == str(scenario_id)]

        if df.empty:
            raise DatasetValidationError(
                f"No weather records found for scenario '{scenario_id}'."
            )

        step_col = "step" if "step" in df.columns else "simulation_step"
        if step_col not in df.columns:
            raise DatasetValidationError(
                "Weather table must contain a 'step' or 'simulation_step' column."
            )

        df = df.sort_values(by=step_col)
        timeline: List[WeatherStepRecord] = []
        for _, row in df.iterrows():
            step_val = int(row[step_col])
            humidity = row.get("humidity_pct", row.get("relative_humidity_pct"))
            wind_speed = row.get("wind_speed_mps", row.get("wind_speed_ms"))
            wind_dir = row.get("wind_direction_deg", row.get("wind_direction_from_deg"))
            precip = row.get("precipitation_mm", row.get("precipitation_mm_10min", 0.0))
            weather = WeatherInput(
                temperature_c=float(row["temperature_c"]),
                humidity_pct=float(humidity),
                wind_speed_mps=float(wind_speed),
                wind_direction_deg=float(wind_dir),
                precipitation_mm=float(precip),
            )
            timeline.append(
                WeatherStepRecord(
                    step=step_val,
                    elapsed_minutes=step_val * settings.step_duration_minutes,
                    weather=weather,
                )
            )
        return timeline

    def get_weather_at_step(
        self, timeline: List[WeatherStepRecord], step: int
    ) -> WeatherStepRecord:
        for record in timeline:
            if record.step == step:
                return record
        raise DatasetValidationError(
            f"Weather for simulation step {step} not found in timeline."
        )

    def list_fire_events(self, events_df: pd.DataFrame) -> List[FireEventSummary]:
        events: List[FireEventSummary] = []
        for idx, row in events_df.iterrows():
            ign_row = int(row["ignition_row"]) if "ignition_row" in row and pd.notna(row["ignition_row"]) else None
            ign_col = int(row["ignition_col"]) if "ignition_col" in row and pd.notna(row["ignition_col"]) else None
            ign_cells_raw = row.get("ignition_cells")
            if ign_row is None and pd.notna(ign_cells_raw):
                first_cell = int(str(ign_cells_raw).split(";")[0])
                ign_row = first_cell // settings.grid_cols
                ign_col = first_cell % settings.grid_cols

            scen = row.get("scenario_id", row.get("weather_scenario"))
            events.append(
                FireEventSummary(
                    event_id=str(row.get("event_id", f"event_{idx}")),
                    scenario_id=str(scen) if pd.notna(scen) else None,
                    ignition_row=ign_row,
                    ignition_col=ign_col,
                    start_step=int(row.get("start_step", 0)),
                    metadata={
                        "ignition_cells": str(ign_cells_raw) if pd.notna(ign_cells_raw) else None,
                    },
                )
            )
        return events

    def list_firefighting_units(
        self, units_df: pd.DataFrame
    ) -> List[FirefightingUnitRecord]:
        units: List[FirefightingUnitRecord] = []
        for idx, row in units_df.iterrows():
            r_val = row.get("row", row.get("start_row"))
            c_val = row.get("col", row.get("start_col"))
            cap_val = row.get("capacity", row.get("water_capacity_litres", 1.0))
            units.append(
                FirefightingUnitRecord(
                    unit_id=str(row.get("unit_id", f"unit_{idx}")),
                    unit_type=str(row.get("unit_type", "crew")),
                    row=int(r_val),
                    col=int(c_val),
                    capacity=float(cap_val),
                    status=str(row.get("status", "available")),
                )
            )
        return units
