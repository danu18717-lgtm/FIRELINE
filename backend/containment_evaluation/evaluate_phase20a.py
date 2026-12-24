"""Phase 20A: Quantitative Baseline vs. Optimized Wildfire Containment Evaluation."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.services.organizer_containment_service import OrganizerResource, step_organizer_containment
from app.services.organizer_dataset_service import load_organizer_resources, load_organizer_terrain
from app.services.organizer_regional_intelligence import build_organizer_regional_intelligence
from app.services.organizer_simulation_service import run_organizer_forecast
from app.services.sensor_fusion_service import reconstruct_fire_state
from app.services.weather_reconstruction_service import reconstruct_weather_fields


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    root = Path(r"C:\Users\danu1\Desktop\My projects\HackHere\organizer_dataset")
    terr = load_organizer_terrain(root / "core_reference" / "terrain.csv")
    elev = np.asarray(terr["elevation_grid"], dtype=float)
    fuel = np.asarray(terr["vegetation_grid"], dtype=float)
    moist = np.asarray(terr["moisture_grid"], dtype=float)
    raw_resources = load_organizer_resources(root / "core_reference" / "resources.csv")

    tp_df = pd.read_csv(root / "thermal_packets.csv")
    wp_df = pd.read_csv(root / "weather_packets.csv")

    scenarios_checkpoints = [("CAL01", 18), ("CAL01", 30), ("CAL01", 42)]
    seeds = list(range(101, 111))  # 10 paired seeds
    strategies = ["none", "nearest_greedy", "priority_greedy", "optimized"]
    horizon_steps = 18  # 180 simulated minutes

    runs: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for sc, cp in scenarios_checkpoints:
        recon = reconstruct_fire_state(tp_df, sc, cp, method="latest", threshold=0.5, window_steps=6)
        w_res = reconstruct_weather_fields(wp_df, sc, cp, spatial_method="idw")
        wu = np.asarray(w_res["wind_u_grid"], dtype=float)
        wv = np.asarray(w_res["wind_v_grid"], dtype=float)
        fc = run_organizer_forecast(
            recon["burning_grid"], terr["elevation_grid"], terr["vegetation_grid"], terr["moisture_grid"],
            w_res["wind_u_grid"], w_res["wind_v_grid"], mode="physics_only", agg_method="noisy_or", n_runs=3, base_seed=42, horizon_steps=6
        )
        intel = build_organizer_regional_intelligence(recon, fc, terr["vegetation_grid"], terr["moisture_grid"])
        unit_scores = {u["unit_id"]: u["threat_score"] for u in intel["ranked_units"]}
        fg0 = np.asarray(recon["burning_grid"], dtype=int)
        init_aff = int((fg0 > 0).sum())

        for seed in seeds:
            for strat in strategies:
                resources = [
                    OrganizerResource(
                        unit_id=r["unit_id"],
                        row=r["row"],
                        col=r["col"],
                        speed_cells_per_step=r["speed_cells_per_step"],
                        remaining_capacity_cells=r["capacity_cells"],
                        max_capacity_cells=r["capacity_cells"],
                        cooldown_steps=r["cooldown_steps"],
                    )
                    for r in raw_resources
                ]
                rng = np.random.default_rng(seed)
                fg = fg0.copy()
                containment_min = None
                t0 = time.perf_counter()
                for s_i in range(1, horizon_steps + 1):
                    fg = step_organizer_containment(resources, fg, elev, fuel, moist, wu, wv, rng, unit_scores, strategy=strat)
                    if containment_min is None and int((fg == 1).sum()) == 0:
                        containment_min = s_i * 10
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                final_aff = int((fg > 0).sum())
                final_burn = int((fg == 1).sum())
                travel_m = round(sum(r.distance_travelled_cells * 100.0 for r in resources), 1)
                supp = sum(r.suppressed_cells for r in resources)
                cap_used = sum(r.max_capacity_cells - r.remaining_capacity_cells for r in resources)

                runs.append({
                    "scenario_id": sc,
                    "checkpoint": cp,
                    "seed": seed,
                    "strategy": strat,
                    "initial_affected_ha": init_aff,
                    "final_affected_ha": final_aff,
                    "newly_affected_ha": max(0, final_aff - init_aff),
                    "final_burning_cells": final_burn,
                    "extinguished": final_burn == 0,
                    "containment_time_min": containment_min,
                    "travel_distance_m": travel_m,
                    "suppressed_cells": supp,
                    "capacity_consumed_cells": cap_used,
                    "latency_ms": dt_ms,
                })

    total_s = round(time.perf_counter() - t_all, 2)
    (out_dir / "run_metrics.json").write_text(json.dumps({"total_runs": len(runs), "total_time_s": total_s, "runs": runs}, indent=2))
    with open(out_dir / "run_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    leaderboard = []
    for strat in strategies:
        sub = [r for r in runs if r["strategy"] == strat]
        fa = [r["final_affected_ha"] for r in sub]
        na = [r["newly_affected_ha"] for r in sub]
        tr = [r["travel_distance_m"] for r in sub]
        sp = [r["suppressed_cells"] for r in sub]
        ext = sum(1 for r in sub if r["extinguished"])
        leaderboard.append({
            "strategy": strat,
            "runs": len(sub),
            "mean_final_affected_ha": round(statistics.mean(fa), 2),
            "median_final_affected_ha": round(statistics.median(fa), 2),
            "std_final_affected_ha": round(statistics.stdev(fa), 2),
            "mean_newly_affected_ha": round(statistics.mean(na), 2),
            "containment_success_rate": round(ext / len(sub), 4),
            "mean_travel_m": round(statistics.mean(tr), 1),
            "mean_suppressed_cells": round(statistics.mean(sp), 2),
        })
    (out_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2))
    for row in leaderboard:
        print(row)
    print(f"Total time: {total_s}s, total runs: {len(runs)}")


if __name__ == "__main__":
    main()
