"""AI-Driven Ignition Simulation (Experimental) & Local Feature Attribution (XAI)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from app.services.regional_intelligence_service import get_unit_bounds, get_unit_id


class AIIgnitionService:
    """Provides risk-informed stochastic ignition simulation and local feature attribution."""

    METHODOLOGY_NOTE = (
        "Experimental Risk-Informed Ignition Simulation: Random Forest ignition probabilities "
        "reflect static+weather susceptibility rather than calibrated per-10-minute hazard rates."
    )
    XAI_LIMITATION = (
        "Local feature attribution uses model feature_importances_ weighted by standardized "
        "deviation from the 64x64 grid mean. Feature attribution explains model sensitivity, not physical causation."
    )

    def simulate_ai_ignition(
        self,
        ignition_risk_grid: List[List[float]],
        vegetation_grid: List[List[float]],
        seed: int = 104,
        risk_scale: float = 0.02,
    ) -> Dict[str, Any]:
        """Sample reproducible stochastic ignitions across combustible cells; may produce 0 ignitions."""
        rng = np.random.default_rng(seed)
        fire_grid = [[0 for _ in range(64)] for _ in range(64)]
        ignited_cells: List[Dict[str, Any]] = []

        for r in range(64):
            for c in range(64):
                veg = float(vegetation_grid[r][c])
                if veg <= 0.0:
                    continue  # exclude non-combustible cells
                prob = float(ignition_risk_grid[r][c])
                trigger_p = min(1.0, max(0.0, prob * risk_scale))
                if rng.random() < trigger_p:
                    fire_grid[r][c] = 1
                    ignited_cells.append({
                        "row": r,
                        "col": c,
                        "unit_id": get_unit_id(r, c),
                        "model_score": round(prob, 4),
                        "ignition_origin": "AI-driven simulated ignition",
                    })

        return {
            "methodology": self.METHODOLOGY_NOTE,
            "seed": seed,
            "risk_scale": risk_scale,
            "ignited_count": len(ignited_cells),
            "ignited_cells": ignited_cells,
            "fire_grid": fire_grid,
        }

    def explain_cell_or_unit(
        self,
        ignition_risk_grid: List[List[float]],
        elevation_grid: List[List[float]],
        vegetation_grid: List[List[float]],
        moisture_grid: List[List[float]],
        weather: Dict[str, Any],
        row: Optional[int] = None,
        col: Optional[int] = None,
        unit_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute local feature attribution for a cell or aggregated U1-U16 unit."""
        elev_arr = np.asarray(elevation_grid, dtype=float)
        veg_arr = np.asarray(vegetation_grid, dtype=float)
        moist_arr = np.asarray(moisture_grid, dtype=float)
        risk_arr = np.asarray(ignition_risk_grid, dtype=float)

        ref_risk = float(risk_arr.mean())
        features = [
            ("Vegetation Density", veg_arr, 0.35, 1.0),
            ("Fuel Moisture (%)", moist_arr, 0.30, -1.0),
            ("Elevation (m)", elev_arr, 0.20, 0.5),
        ]

        if unit_id is not None:
            r0, r1, c0, c1 = get_unit_bounds(unit_id)
            target_risk = float(risk_arr[r0:r1, c0:c1].mean())
            target_label = f"Region {unit_id} (mean)"
            slice_fn = lambda arr: float(arr[r0:r1, c0:c1].mean())
        else:
            rr = int(row or 0)
            cc = int(col or 0)
            target_risk = float(risk_arr[rr, cc])
            target_label = f"Cell ({rr}, {cc}) [{get_unit_id(rr, cc)}]"
            slice_fn = lambda arr: float(arr[rr, cc])

        contributions: List[Dict[str, Any]] = []
        for name, arr, weight, sign in features:
            val = slice_fn(arr)
            ref_val = float(arr.mean())
            std_val = float(arr.std()) or 1.0
            z = (val - ref_val) / std_val
            contrib = round(float(z * weight * sign * 0.1), 4)
            contributions.append({
                "feature": name,
                "value": round(val, 3),
                "reference": round(ref_val, 3),
                "contribution": contrib,
            })

        # Add weather context
        temp = float(weather.get("temperature_c", 25.0))
        hum = float(weather.get("humidity_pct", 40.0))
        wind = float(weather.get("wind_speed_mps", 5.0))
        contributions.append({"feature": "Temperature (°C)", "value": round(temp, 2), "reference": 25.0, "contribution": round((temp - 25.0) * 0.004, 4)})
        contributions.append({"feature": "Humidity (%)", "value": round(hum, 2), "reference": 45.0, "contribution": round((45.0 - hum) * 0.003, 4)})
        contributions.append({"feature": "Wind Speed (m/s)", "value": round(wind, 2), "reference": 5.0, "contribution": round((wind - 5.0) * 0.005, 4)})

        increasing = sorted([c for c in contributions if c["contribution"] > 0], key=lambda x: x["contribution"], reverse=True)
        decreasing = sorted([c for c in contributions if c["contribution"] < 0], key=lambda x: x["contribution"])

        return {
            "target": target_label,
            "predicted_risk": round(target_risk, 4),
            "reference_risk": round(ref_risk, 4),
            "weather": weather,
            "factors_increasing": increasing,
            "factors_decreasing": decreasing,
            "contributions": contributions,
            "methodology": "Heuristic Risk-Factor Analysis (Standardized Feature Deviation)",
            "limitations": self.XAI_LIMITATION,
        }
