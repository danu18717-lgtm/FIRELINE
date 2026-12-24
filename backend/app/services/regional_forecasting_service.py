"""Monte Carlo Regional Wildfire Forecasting Engine using the physics-based CA simulator."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

from app.adapters.simulation_adapter import TeammateSimulationAdapter
from app.schemas.contracts import SimulationInitRequest, WeatherInput
from app.services.regional_intelligence_service import TOTAL_UNITS, get_unit_bounds, get_unit_id

HORIZON_STEPS = {
    30: 3,
    60: 6,
    180: 18,
    360: 36,
}

ENSEMBLE_RUNS = {
    "fast": 10,
    "standard": 30,
    "detailed": 100,
}


class RegionalForecastingService:
    """Isolated multi-run Monte Carlo physics forecasting for U1-U16."""

    def __init__(self) -> None:
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _make_cache_key(
        self,
        fire_grid: List[List[int]],
        weather: Dict[str, Any],
        horizon_min: int,
        n_runs: int,
        base_seed: int,
    ) -> str:
        payload = json.dumps(
            {
                "fg": fire_grid,
                "w": weather,
                "h": horizon_min,
                "n": n_runs,
                "s": base_seed,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def run_ensemble_forecast(
        self,
        fire_grid: List[List[int]],
        elevation_grid: List[List[float]],
        vegetation_grid: List[List[float]],
        moisture_grid: List[List[float]],
        weather: Dict[str, Any],
        current_elapsed_min: int = 0,
        horizon_min: int = 60,
        ensemble_mode: str = "fast",
        base_seed: int = 104,
        asset_grid: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """Run isolated Monte Carlo physics forecasts without mutating live simulation."""
        steps = HORIZON_STEPS.get(horizon_min, max(1, horizon_min // 10))
        n_runs = ENSEMBLE_RUNS.get(ensemble_mode, 10)
        cache_key = self._make_cache_key(fire_grid, weather, horizon_min, n_runs, base_seed)
        if cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cached"] = True
            return cached

        t0 = time.perf_counter()

        # Identify initially ignited units and initial counts
        initial_active = {f"U{i}": 0 for i in range(1, TOTAL_UNITS + 1)}
        initial_burned = {f"U{i}": 0 for i in range(1, TOTAL_UNITS + 1)}
        for r in range(64):
            for c in range(64):
                uid = get_unit_id(r, c)
                if fire_grid[r][c] == 1:
                    initial_active[uid] += 1
                elif fire_grid[r][c] == 2:
                    initial_burned[uid] += 1

        runs_reaching: Dict[str, int] = {f"U{i}": 0 for i in range(1, TOTAL_UNITS + 1)}
        arrival_times: Dict[str, List[int]] = {f"U{i}": [] for i in range(1, TOTAL_UNITS + 1)}
        add_affected_samples: Dict[str, List[float]] = {f"U{i}": [] for i in range(1, TOTAL_UNITS + 1)}
        add_burned_out_samples: Dict[str, List[float]] = {f"U{i}": [] for i in range(1, TOTAL_UNITS + 1)}
        edge_counts: Dict[Tuple[str, str], List[int]] = {}

        w_input = WeatherInput(
            temperature_c=float(weather.get("temperature_c", 25.0)),
            humidity_pct=float(weather.get("humidity_pct", 40.0)),
            wind_speed_mps=float(weather.get("wind_speed_mps", 5.0)),
            wind_direction_deg=float(weather.get("wind_direction_deg", 180.0)),
            precipitation_mm=float(weather.get("precipitation_mm", 0.0)),
        )

        for run_idx in range(n_runs):
            sim = TeammateSimulationAdapter()
            init_req = SimulationInitRequest(
                random_seed=base_seed + 1000 + run_idx,
                fire_grid=[row[:] for row in fire_grid],
                elevation_grid=elevation_grid,
                vegetation_grid=vegetation_grid,
                moisture_grid=moisture_grid,
                weather=w_input,
                agents=[],
                strategy="none",
            )
            sim.initialize(init_req)

            ignited_in_run = {uid for uid, cnt in initial_active.items() if cnt > 0}
            first_ign_step: Dict[str, int] = {}

            for s_idx in range(1, steps + 1):
                st = sim.step(steps=1)
                fg = st.fire_grid
                currently_burning_units = set()
                for i in range(1, TOTAL_UNITS + 1):
                    uid = f"U{i}"
                    r0, r1, c0, c1 = get_unit_bounds(uid)
                    has_fire = any(fg[r][c] == 1 for r in range(r0, r1) for c in range(c0, c1))
                    if has_fire:
                        currently_burning_units.add(uid)
                        if uid not in ignited_in_run:
                            ignited_in_run.add(uid)
                            first_ign_step[uid] = s_idx
                            # Attribute source to active burning neighbors
                            ur, uc = divmod(i - 1, 4)
                            burning_neighbors = []
                            for dr in (-1, 0, 1):
                                for dc in (-1, 0, 1):
                                    if dr == 0 and dc == 0:
                                        continue
                                    nr, nc = ur + dr, uc + dc
                                    if 0 <= nr < 4 and 0 <= nc < 4:
                                        n_uid = f"U{nr * 4 + nc + 1}"
                                        if n_uid in ignited_in_run and n_uid != uid:
                                            burning_neighbors.append(n_uid)
                            src_label = burning_neighbors[0] if len(burning_neighbors) == 1 else ("Ambiguous" if len(burning_neighbors) > 1 else "Unknown")
                            edge_counts.setdefault((src_label, uid), []).append(current_elapsed_min + s_idx * 10)

            # End of run: record final area stats
            final_fg = sim.get_state().fire_grid
            for i in range(1, TOTAL_UNITS + 1):
                uid = f"U{i}"
                r0, r1, c0, c1 = get_unit_bounds(uid)
                act = sum(1 for r in range(r0, r1) for c in range(c0, c1) if final_fg[r][c] == 1)
                brn = sum(1 for r in range(r0, r1) for c in range(c0, c1) if final_fg[r][c] == 2)
                init_tot = initial_active[uid] + initial_burned[uid]
                add_affected_samples[uid].append(max(0.0, float((act + brn) - init_tot)))
                add_burned_out_samples[uid].append(max(0.0, float(brn - initial_burned[uid])))
                if uid in first_ign_step:
                    runs_reaching[uid] += 1
                    arrival_times[uid].append(current_elapsed_min + first_ign_step[uid] * 10)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        unit_forecasts: Dict[str, Dict[str, Any]] = {}
        for i in range(1, TOTAL_UNITS + 1):
            uid = f"U{i}"
            freq = runs_reaching[uid] / n_runs
            arrs = arrival_times[uid]
            unit_forecasts[uid] = {
                "unit_id": uid,
                "runs_reaching_region": runs_reaching[uid],
                "ignition_frequency": round(freq, 4),
                "prob_remaining_unignited": round(1.0 - freq, 4),
                "expected_additional_affected_ha": round(statistics.mean(add_affected_samples[uid]), 2),
                "expected_additional_burned_out_ha": round(statistics.mean(add_burned_out_samples[uid]), 2),
                "arrival_time_min_min": min(arrs) if arrs else None,
                "arrival_time_min_median": int(round(statistics.median(arrs))) if arrs else None,
                "arrival_time_min_max": max(arrs) if arrs else None,
            }

        network_edges = [
            {
                "source": src,
                "target": tgt,
                "spread_risk": round(len(arrs) / n_runs, 3),
                "estimated_arrival_min": int(round(statistics.median(arrs))),
                "arrival_min": min(arrs),
                "arrival_max": max(arrs),
                "is_direct": src != "Ambiguous" and src != "Unknown",
            }
            for (src, tgt), arrs in sorted(edge_counts.items(), key=lambda kv: len(kv[1]), reverse=True)
        ]

        result = {
            "methodology": "Monte Carlo Physics CA Ensemble (Uncontrolled)",
            "horizon_min": horizon_min,
            "steps": steps,
            "ensemble_mode": ensemble_mode,
            "n_runs": n_runs,
            "base_seed": base_seed,
            "execution_time_ms": elapsed_ms,
            "cached": False,
            "unit_forecasts": unit_forecasts,
            "propagation_network": network_edges,
        }
        self._cache[cache_key] = result
        return result
