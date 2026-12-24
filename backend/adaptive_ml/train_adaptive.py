"""Phase 21A: FIRELINE Adaptive Propagation Engine (native NaN-aware training & 31-subset evaluation)."""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
TARGET = "ignited_next_step"
SEED = 42


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    manifest = json.loads((out_dir.parent / "operational_ml" / "split_manifest.json").read_text())
    df = pd.read_csv(out_dir.parents[1] / "organizer_dataset" / "core_reference" / "historical_transitions.csv").drop_duplicates().copy()

    df_tr = df[df["scenario_id"].isin(manifest["train_scenarios"])]
    df_va = df[df["scenario_id"].isin(manifest["val_scenarios"])]
    df_te = df[df["scenario_id"].isin(manifest["test_scenarios"])]

    X_tr_full, y_tr_full = df_tr[FEATURES].to_numpy(dtype=float), df_tr[TARGET].to_numpy(dtype=int)
    X_va, y_va = df_va[FEATURES].to_numpy(dtype=float), df_va[TARGET].to_numpy(dtype=int)
    X_te, y_te = df_te[FEATURES].to_numpy(dtype=float), df_te[TARGET].to_numpy(dtype=int)

    # Feature masking after splitting (preserve complete rows + 2x masked copies)
    rng = np.random.default_rng(SEED)
    X_masked_list = [X_tr_full]
    y_masked_list = [y_tr_full]
    for _ in range(2):
        Xm = X_tr_full.copy()
        for i in range(len(Xm)):
            mask = rng.random(len(FEATURES)) < 0.35
            if mask.all():
                mask[rng.integers(0, len(FEATURES))] = False
            Xm[i, mask] = np.nan
        X_masked_list.append(Xm)
        y_masked_list.append(y_tr_full)

    X_tr_aug = np.vstack(X_masked_list)
    y_tr_aug = np.concatenate(y_masked_list)

    t0 = time.perf_counter()
    clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=SEED)
    clf.fit(X_tr_aug, y_tr_aug)
    train_s = round(time.perf_counter() - t0, 2)

    # Evaluate all 31 nonempty feature combinations on validation
    combo_metrics: Dict[str, Dict[str, Any]] = {}
    for k in range(1, len(FEATURES) + 1):
        for idxs in itertools.combinations(range(len(FEATURES)), k):
            Xm_va = np.full_like(X_va, np.nan)
            Xm_va[:, list(idxs)] = X_va[:, list(idxs)]
            prob = clf.predict_proba(Xm_va)[:, 1]
            key = ",".join(FEATURES[i] for i in idxs)
            combo_metrics[key] = {
                "n_features": k,
                "val_ap": round(float(average_precision_score(y_va, prob)), 4),
                "val_roc_auc": round(float(roc_auc_score(y_va, prob)), 4),
                "val_brier": round(float(brier_score_loss(y_va, prob)), 5),
            }

    # Held-out test evaluation (complete features)
    te_prob = clf.predict_proba(X_te)[:, 1]
    test_metrics = {
        "test_ap": round(float(average_precision_score(y_te, te_prob)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, te_prob)), 4),
        "test_f1_at_03": round(float(f1_score(y_te, (te_prob >= 0.3).astype(int), zero_division=0)), 4),
        "test_brier": round(float(brier_score_loss(y_te, te_prob)), 5),
    }

    # Marginal validation AP gain per feature
    full_ap = combo_metrics[",".join(FEATURES)]["val_ap"]
    recommendations = {}
    for idx, f in enumerate(FEATURES):
        without_key = ",".join(FEATURES[i] for i in range(len(FEATURES)) if i != idx)
        gain = round(full_ap - combo_metrics[without_key]["val_ap"], 4)
        recommendations[f] = {"marginal_val_ap_gain": gain}

    joblib.dump(clf, out_dir / "model.joblib")
    (out_dir / "feature_schema.json").write_text(json.dumps({"features": FEATURES, "target": TARGET}, indent=2))
    (out_dir / "combination_metrics.json").write_text(json.dumps(combo_metrics, indent=2))
    (out_dir / "recommendations.json").write_text(json.dumps(recommendations, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps({
        "model": "HistGradientBoostingClassifier",
        "train_s": train_s,
        "full_val_ap": full_ap,
        "test_metrics": test_metrics,
    }, indent=2))

    checksums = {
        fn: hashlib.sha256((out_dir / fn).read_bytes()).hexdigest()
        for fn in ["model.joblib", "feature_schema.json", "combination_metrics.json", "recommendations.json", "metrics.json"]
    }
    (out_dir / "checksums.json").write_text(json.dumps(checksums, indent=2))
    print(f"Trained in {train_s}s | Full Val AP={full_ap} | Test AP={test_metrics['test_ap']} ROC_AUC={test_metrics['test_roc_auc']}")


if __name__ == "__main__":
    main()
