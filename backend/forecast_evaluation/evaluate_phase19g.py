"""Phase 19G: Quantitative Multi-Horizon Wildfire Forecast Validation & Method Selection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from app.services.organizer_dataset_service import load_organizer_terrain
from app.services.organizer_simulation_service import run_organizer_forecast, step_organizer_fire
from app.services.sensor_fusion_service import reconstruct_fire_state
from app.services.weather_reconstruction_service import reconstruct_weather_fields
from operational_ml.predict_propagation import OperationalPropagationPredictor


def _grid_from_truth(sub_df: pd.DataFrame, col: str) -> np.ndarray:
    g = np.zeros((64, 64), dtype=int)
    for _, row in sub_df.iterrows():
        cid = str(row["cell_id"])
        idx = int(cid[1:]) if cid.startswith("C") else int(cid)
        r, c = divmod(idx, 64)
        g[r, c] = int(row[col])
    return g


def _eval_forecast_probs(y_true: np.ndarray, prob: np.ndarray, th: float = 0.3) -> Dict[str, Any]:
    pred = (prob >= th).astype(int)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    return {
        "ap": round(float(average_precision_score(y_true, prob)), 4) if y_true.sum() > 0 else 0.0,
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4) if len(np.unique(y_true)) > 1 else None,
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "iou": round(tp / max(1, tp + fp + fn), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, np.clip(prob, 0.0, 1.0))), 5),
        "actual_new": int(y_true.sum()),
        "pred_new": int(pred.sum()),
        "area_err_ha": abs(int(pred.sum()) - int(y_true.sum())),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    root = Path(r"C:\Users\danu1\Desktop\My projects\HackHere\organizer_dataset")
    terr = load_organizer_terrain(root / "core_reference" / "terrain.csv")
    elev = np.asarray(terr["elevation_grid"], dtype=float)
    fuel = np.asarray(terr["vegetation_grid"], dtype=float)
    moist = np.asarray(terr["moisture_grid"], dtype=float)

    tp_df = pd.read_csv(root / "thermal_packets.csv")
    wp_df = pd.read_csv(root / "weather_packets.csv")
    ct_df = pd.read_csv(root / "calibration_truth.csv")
    cp_df = pd.read_csv(root / "checkpoints.csv")
    sc_df = pd.read_csv(root / "scenario_catalog.csv")

    cal_sc = str(ct_df["scenario_id"].iloc[0])
    steps = sorted(ct_df["cutoff_step"].unique().tolist())
    predictor = OperationalPropagationPredictor()

    configs = [
        ("physics_only", "max"),
        ("physics_only", "noisy_or"),
        ("ml_guided", "max"),
        ("ml_guided", "noisy_or"),
        ("hybrid", "max"),
        ("hybrid", "noisy_or"),
    ]

    leaderboard: List[Dict[str, Any]] = []
    for track in ("operational", "oracle"):
        for mode, agg in configs:
            f1_30, ap_30, f1_60, ap_60, lat_ms = [], [], [], [], []
            for st in steps:
                sub_t = ct_df[(ct_df["scenario_id"] == cal_sc) & (ct_df["cutoff_step"] == st)]
                y_new3 = _grid_from_truth(sub_t, "new_affected_3").ravel()
                y_new6 = _grid_from_truth(sub_t, "new_affected_6").ravel()

                if track == "operational":
                    recon = reconstruct_fire_state(tp_df, cal_sc, int(st), method="latest", threshold=0.5, window_steps=6)
                    fg0 = np.asarray(recon["burning_grid"], dtype=int)
                else:
                    fg0 = _grid_from_truth(sub_t, "burning_now")

                w_res = reconstruct_weather_fields(wp_df, cal_sc, int(st), spatial_method="idw")
                wu = np.asarray(w_res["wind_u_grid"], dtype=float)
                wv = np.asarray(w_res["wind_v_grid"], dtype=float)

                t0 = time.perf_counter()
                n_runs = 5
                new3_freq = np.zeros((64, 64), dtype=float)
                new6_freq = np.zeros((64, 64), dtype=float)
                for r_idx in range(n_runs):
                    rng = np.random.default_rng(42 + r_idx)
                    fg = fg0.copy()
                    for s_i in range(1, 7):
                        fg = step_organizer_fire(fg, elev, fuel, moist, wu, wv, rng, mode=mode, agg_method=agg, predictor=predictor if mode != "physics_only" else None)
                        if s_i == 3:
                            new3_freq += ((fg > 0) & (fg0 == 0)).astype(float)
                        if s_i == 6:
                            new6_freq += ((fg > 0) & (fg0 == 0)).astype(float)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                m3 = _eval_forecast_probs(y_new3, (new3_freq / n_runs).ravel(), th=0.3)
                m6 = _eval_forecast_probs(y_new6, (new6_freq / n_runs).ravel(), th=0.3)
                f1_30.append(m3["f1"]); ap_30.append(m3["ap"])
                f1_60.append(m6["f1"]); ap_60.append(m6["ap"])

            leaderboard.append({
                "track": track,
                "mode": mode,
                "agg_method": agg,
                "mean_ap_30m": round(float(np.mean(ap_30)), 4),
                "mean_f1_30m": round(float(np.mean(f1_30)), 4),
                "mean_ap_60m": round(float(np.mean(ap_60)), 4),
                "mean_f1_60m": round(float(np.mean(f1_60)), 4),
                "mean_latency_ms": round(float(np.mean(lat_ms)), 1),
            })

    op_rows = [r for r in leaderboard if r["track"] == "operational"]
    best_cfg = max(op_rows, key=lambda r: (r["mean_ap_60m"], r["mean_f1_60m"]))

    # Blind scenario forecasts using selected config
    blind_scs = sc_df[sc_df["scenario_id"] != cal_sc]["scenario_id"].tolist()
    blind_forecasts = []
    for bsc in blind_scs:
        b_steps = cp_df[cp_df["scenario_id"] == bsc]["cutoff_step"].tolist()
        for bst in b_steps[:2]:
            recon = reconstruct_fire_state(tp_df, bsc, int(bst), method="latest", threshold=0.5, window_steps=6)
            w_res = reconstruct_weather_fields(wp_df, bsc, int(bst), spatial_method="idw")
            fc = run_organizer_forecast(
                recon["burning_grid"],
                terr["elevation_grid"],
                terr["vegetation_grid"],
                terr["moisture_grid"],
                w_res["wind_u_grid"],
                w_res["wind_v_grid"],
                mode=best_cfg["mode"],
                agg_method=best_cfg["agg_method"],
                n_runs=5,
                base_seed=42,
                horizon_steps=6,
            )
            blind_forecasts.append({"scenario_id": bsc, "cutoff_step": int(bst), "forecast": fc})

    (out_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2))
    (out_dir / "selected_config.json").write_text(json.dumps(best_cfg, indent=2))
    (out_dir / "blind_forecasts.json").write_text(json.dumps(blind_forecasts, indent=2))

    for r in leaderboard:
        print(f"{r['track']:11s} | {r['mode']:12s} | {r['agg_method']:8s} | AP30={r['mean_ap_30m']:.4f} F1_30={r['mean_f1_30m']:.4f} | AP60={r['mean_ap_60m']:.4f} F1_60={r['mean_f1_60m']:.4f} | {r['mean_latency_ms']}ms")
    print("Selected:", best_cfg)


if __name__ == "__main__":
    main()
