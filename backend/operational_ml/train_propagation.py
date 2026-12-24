"""Reproducible Phase 19E training & evaluation for organizer_dataset/core_reference/historical_transitions.csv."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
TARGET = "ignited_next_step"
SEED = 42


def _eval_metrics(y_true: np.ndarray, prob: np.ndarray, th: float = 0.5) -> Dict[str, Any]:
    pred = (prob >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "average_precision": round(float(average_precision_score(y_true, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6))), 4),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(prob, 0.0, 1.0))), 5),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    data_path = out_dir.parents[1] / "organizer_dataset" / "core_reference" / "historical_transitions.csv"
    df_raw = pd.read_csv(data_path)
    df = df_raw.drop_duplicates().copy()

    scenarios = sorted(df["scenario_id"].unique().tolist())
    rng = np.random.default_rng(SEED)
    rng.shuffle(scenarios)
    n_sc = len(scenarios)
    n_tr = max(1, int(round(0.70 * n_sc)))
    n_va = max(1, int(round(0.15 * n_sc)))
    tr_sc = scenarios[:n_tr]
    va_sc = scenarios[n_tr : n_tr + n_va]
    te_sc = scenarios[n_tr + n_va :]

    df_tr = df[df["scenario_id"].isin(tr_sc)]
    df_va = df[df["scenario_id"].isin(va_sc)]
    df_te = df[df["scenario_id"].isin(te_sc)]

    X_tr, y_tr = df_tr[FEATURES].to_numpy(), df_tr[TARGET].to_numpy()
    X_va, y_va = df_va[FEATURES].to_numpy(), df_va[TARGET].to_numpy()
    X_te, y_te = df_te[FEATURES].to_numpy(), df_te[TARGET].to_numpy()

    candidates = {
        "LogisticRegression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=SEED)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=SEED, n_jobs=-1)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=SEED)),
        ]),
    }

    leaderboard: List[Dict[str, Any]] = []
    # Baselines
    prev_tr = float(y_tr.mean())
    leaderboard.append({"model": "AlwaysNegative", "val": _eval_metrics(y_va, np.zeros_like(y_va, dtype=float))})
    leaderboard.append({"model": "ClassPrevalence", "val": _eval_metrics(y_va, np.full_like(y_va, prev_tr, dtype=float))})

    best_name, best_ap, best_pipe = "", -1.0, None
    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_s = round(time.perf_counter() - t0, 3)
        t1 = time.perf_counter()
        va_prob = pipe.predict_proba(X_va)[:, 1]
        inf_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        m = _eval_metrics(y_va, va_prob)
        m["train_s"] = train_s
        m["val_inf_ms"] = inf_ms
        leaderboard.append({"model": name, "val": m})
        if m["average_precision"] > best_ap:
            best_ap = m["average_precision"]
            best_name = name
            best_pipe = pipe

    # Select thresholds on validation
    va_prob_best = best_pipe.predict_proba(X_va)[:, 1]
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.1, 0.9, 17):
        f1 = f1_score(y_va, (va_prob_best >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), round(float(th), 2)

    thresholds = {
        "balanced": best_th,
        "recall_oriented": round(max(0.1, best_th - 0.15), 2),
        "high_confidence": round(min(0.9, best_th + 0.15), 2),
    }

    # Final untouched test evaluation
    te_prob = best_pipe.predict_proba(X_te)[:, 1]
    test_metrics = _eval_metrics(y_te, te_prob, th=thresholds["balanced"])

    # Export artifacts
    joblib.dump(best_pipe, out_dir / "model.joblib")
    (out_dir / "feature_config.json").write_text(json.dumps({"features": FEATURES, "target": TARGET}, indent=2))
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out_dir / "split_manifest.json").write_text(json.dumps({
        "seed": SEED,
        "raw_rows": len(df_raw),
        "dedup_rows": len(df),
        "train_scenarios": tr_sc,
        "val_scenarios": va_sc,
        "test_scenarios": te_sc,
        "train_rows": len(df_tr),
        "val_rows": len(df_va),
        "test_rows": len(df_te),
    }, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps({
        "selected_model": best_name,
        "leaderboard": leaderboard,
        "test_metrics": test_metrics,
    }, indent=2))

    checksums = {}
    for fname in ["model.joblib", "feature_config.json", "thresholds.json", "split_manifest.json", "metrics.json"]:
        checksums[fname] = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
    (out_dir / "checksums.json").write_text(json.dumps(checksums, indent=2))

    print("Selected:", best_name, "Val AP:", best_ap, "Best th:", best_th)
    print("Test metrics:", json.dumps(test_metrics))


if __name__ == "__main__":
    main()
