"""Phase 19C: Causal Thermal Sensor Fusion & Current Fire State Reconstruction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from app.services.organizer_dataset_service import normalize_thermal_value
from app.services.regional_intelligence_service import get_unit_id


def reconstruct_fire_state(
    thermal_packets_df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    method: str = "quality_recency",
    threshold: float = 0.5,
    window_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Causally reconstruct 64x64 current fire state at cutoff_step (event_step <= T and available_step <= T)."""
    df = thermal_packets_df[
        (thermal_packets_df["scenario_id"] == scenario_id)
        & (thermal_packets_df["event_step"] <= cutoff_step)
        & (thermal_packets_df["available_step"] <= cutoff_step)
    ].copy()
    if window_steps is not None:
        df = df[df["event_step"] >= cutoff_step - window_steps].copy()

    # Remove exact duplicate packets while preserving independent sensor observations
    df = df.drop_duplicates(subset=["packet_id", "source_id", "cell_id", "event_step"], keep="first")
    df = df[df["thermal_value"].notna()].copy()

    evidence_grid = np.zeros((64, 64), dtype=float)
    burning_grid = np.zeros((64, 64), dtype=int)
    observed_mask = np.zeros((64, 64), dtype=bool)
    sensor_count_grid = np.zeros((64, 64), dtype=int)

    if not df.empty:
        df["norm_val"] = [
            normalize_thermal_value(float(v), str(u))
            for v, u in zip(df["thermal_value"], df["thermal_unit"])
        ]
        df["q_weight"] = df["quality_hint"].fillna(0.5).astype(float).clip(0.05, 1.0)
        df["age"] = (cutoff_step - df["event_step"].astype(int)).clip(lower=0)

        if method == "latest":
            latest = df.sort_values(["event_step","available_step"], kind="stable").drop_duplicates("cell_id",keep="last")
            ids = latest.cell_id.astype(str).str.lstrip("C").astype(int).to_numpy()
            if (ids < 0).any() or (ids >= 4096).any():
                raise ValueError("Thermal cell outside the terrain grid")
            observed_mask.flat[ids] = True
            sensor_count_grid.flat[ids] = df.groupby("cell_id").source_id.nunique().reindex(latest.cell_id).to_numpy()
            evidence_grid.flat[ids] = latest.norm_val.round(4).to_numpy()
            burning_grid.flat[ids] = (latest.norm_val >= threshold).to_numpy()

        for cid, grp in (() if method == "latest" else df.groupby("cell_id")):
            cid_str = str(cid)
            idx = int(cid_str[1:]) if cid_str.startswith("C") else int(cid_str)
            r, c = divmod(idx, 64)
            observed_mask[r, c] = True
            sensor_count_grid[r, c] = int(grp["source_id"].nunique())

            if method == "quality_weighted":
                w = grp["q_weight"].to_numpy()
                score = float(np.average(grp["norm_val"].to_numpy(), weights=w))
            elif method == "robust_median":
                score = float(np.median(grp["norm_val"].to_numpy()))
            else:  # quality_recency
                w = grp["q_weight"].to_numpy() * np.exp(-0.15 * grp["age"].to_numpy())
                score = float(np.average(grp["norm_val"].to_numpy(), weights=w))

            evidence_grid[r, c] = round(score, 4)
            if score >= threshold:
                burning_grid[r, c] = 1

    observed_cells = int(observed_mask.sum())
    burning_cells = int((burning_grid == 1).sum())

    # Regional aggregation U1-U16
    units_summary: List[Dict[str, Any]] = []
    for i in range(1, 17):
        uid = f"U{i}"
        ur, uc = divmod(i - 1, 4)
        r0, r1 = ur * 16, (ur + 1) * 16
        c0, c1 = uc * 16, (uc + 1) * 16
        u_obs = int(observed_mask[r0:r1, c0:c1].sum())
        u_burn = int((burning_grid[r0:r1, c0:c1] == 1).sum())
        u_ev = evidence_grid[r0:r1, c0:c1]
        units_summary.append({
            "unit_id": uid,
            "estimated_burning_cells": u_burn,
            "observed_cells": u_obs,
            "observation_coverage": round(u_obs / 256.0, 4),
            "max_evidence": round(float(u_ev.max()), 4),
            "mean_evidence": round(float(u_ev[observed_mask[r0:r1, c0:c1]].mean()), 4) if u_obs > 0 else None,
        })

    return {
        "scenario_id": scenario_id,
        "cutoff_step": cutoff_step,
        "method": method,
        "threshold": threshold,
        "observed_cells": observed_cells,
        "observation_coverage": round(observed_cells / 4096.0, 4),
        "estimated_burning_cells": burning_cells,
        "evidence_grid": evidence_grid.tolist(),
        "burning_grid": burning_grid.tolist(),
        "observed_mask": observed_mask.tolist(),
        "units_summary": units_summary,
    }


def evaluate_against_calibration_truth(
    truth_df: pd.DataFrame,
    recon: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate reconstructed burning_grid/evidence_grid against calibration_truth.csv."""
    sc = recon["scenario_id"]
    step = recon["cutoff_step"]
    sub = truth_df[(truth_df["scenario_id"] == sc) & (truth_df["cutoff_step"] == step)].copy()
    if sub.empty:
        return {"error": f"No calibration truth for {sc} at cutoff {step}"}

    ev_grid = np.asarray(recon["evidence_grid"], dtype=float)
    burn_grid = np.asarray(recon["burning_grid"], dtype=int)

    y_true, y_pred, y_score = [], [], []
    for _, row in sub.iterrows():
        cid = str(row["cell_id"])
        idx = int(cid[1:]) if cid.startswith("C") else int(cid)
        r, c = divmod(idx, 64)
        y_true.append(int(row["burning_now"]))
        y_pred.append(int(burn_grid[r, c]))
        y_score.append(float(ev_grid[r, c]))

    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    y_s = np.asarray(y_score)
    tp = int(((y_t == 1) & (y_p == 1)).sum())
    fp = int(((y_t == 0) & (y_p == 1)).sum())
    tn = int(((y_t == 0) & (y_p == 0)).sum())
    fn = int(((y_t == 1) & (y_p == 0)).sum())

    return {
        "scenario_id": sc,
        "cutoff_step": step,
        "method": recon["method"],
        "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
        "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_t, y_s)), 4) if len(np.unique(y_t)) > 1 else None,
        "avg_precision": round(float(average_precision_score(y_t, y_s)), 4) if len(np.unique(y_t)) > 1 else None,
        "iou": round(tp / max(1, tp + fp + fn), 4),
        "brier_score": round(float(brier_score_loss(y_t, np.clip(y_s, 0.0, 1.0))), 5),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "observation_coverage": recon["observation_coverage"],
    }


def build_causal_cell_features(
    thermal_packets_df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    window_steps: int = 6,
) -> np.ndarray:
    """Build 12 causal spatial-temporal features per cell (4096 x 12) using only observations <= cutoff_step."""
    df = thermal_packets_df[
        (thermal_packets_df["scenario_id"] == scenario_id)
        & (thermal_packets_df["event_step"] <= cutoff_step)
        & (thermal_packets_df["available_step"] <= cutoff_step)
        & (thermal_packets_df["event_step"] >= cutoff_step - window_steps)
    ].copy()
    df = df.drop_duplicates(subset=["packet_id", "source_id", "cell_id", "event_step"], keep="first")
    df = df[df["thermal_value"].notna()].copy()

    latest_g = np.zeros((64, 64), dtype=float)
    max_g = np.zeros((64, 64), dtype=float)
    mean_g = np.zeros((64, 64), dtype=float)
    std_g = np.zeros((64, 64), dtype=float)
    age_g = np.full((64, 64), 99.0, dtype=float)
    cnt_g = np.zeros((64, 64), dtype=float)
    src_g = np.zeros((64, 64), dtype=float)
    q_g = np.zeros((64, 64), dtype=float)
    obs_g = np.zeros((64, 64), dtype=float)

    if not df.empty:
        df["norm_val"] = [
            normalize_thermal_value(float(v), str(u))
            for v, u in zip(df["thermal_value"], df["thermal_unit"])
        ]
        df["q_weight"] = df["quality_hint"].fillna(0.5).astype(float).clip(0.05, 1.0)
        for cid, grp in df.groupby("cell_id"):
            cid_str = str(cid)
            idx = int(cid_str[1:]) if cid_str.startswith("C") else int(cid_str)
            r, c = divmod(idx, 64)
            vals = grp["norm_val"].to_numpy()
            latest_row = grp.sort_values(["event_step", "available_step"]).iloc[-1]
            latest_g[r, c] = float(latest_row["norm_val"])
            max_g[r, c] = float(vals.max())
            mean_g[r, c] = float(vals.mean())
            std_g[r, c] = float(vals.std()) if len(vals) > 1 else 0.0
            age_g[r, c] = float(cutoff_step - int(grp["event_step"].max()))
            cnt_g[r, c] = float(len(vals))
            src_g[r, c] = float(grp["source_id"].nunique())
            q_g[r, c] = float(grp["q_weight"].mean())
            obs_g[r, c] = 1.0

    # 4-neighbor max and 8-neighbor mean from causal max_g
    nbr4_max = np.zeros((64, 64), dtype=float)
    nbr8_mean = np.zeros((64, 64), dtype=float)
    for r in range(64):
        for c in range(64):
            n4 = [max_g[r + dr, c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < 64 and 0 <= c + dc < 64]
            n8 = [max_g[r + dr, c + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr != 0 or dc != 0) and 0 <= r + dr < 64 and 0 <= c + dc < 64]
            nbr4_max[r, c] = max(n4) if n4 else 0.0
            nbr8_mean[r, c] = sum(n8) / len(n8) if n8 else 0.0

    feats = np.stack([
        latest_g.ravel(),
        max_g.ravel(),
        mean_g.ravel(),
        std_g.ravel(),
        age_g.ravel(),
        cnt_g.ravel(),
        src_g.ravel(),
        q_g.ravel(),
        obs_g.ravel(),
        nbr4_max.ravel(),
        nbr8_mean.ravel(),
        np.full(4096, float(cutoff_step)),
    ], axis=1)
    return feats
