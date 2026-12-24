"""Phase 21A: Adaptive Propagation Inference Engine (supports incomplete feature vectors)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]


class AdaptivePropagationPredictor:
    """Predicts next-step transition probability for complete or incomplete feature vectors."""

    def __init__(self, model_dir: Path | None = None) -> None:
        base = model_dir or Path(__file__).resolve().parent
        self.model = joblib.load(base / "model.joblib")
        self.recommendations = json.loads((base / "recommendations.json").read_text())
        self.combo_metrics = json.loads((base / "combination_metrics.json").read_text())

    def predict(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Ignore unsupported extra attributes, map missing to NaN, and return probability + recommendations."""
        vec: List[float] = []
        present: List[str] = []
        missing: List[str] = []
        for f in FEATURES:
            val = sample.get(f)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                vec.append(np.nan)
                missing.append(f)
            else:
                vec.append(float(val))
                present.append(f)

        if not present:
            raise ValueError("Insufficient input: at least one canonical predictive feature is required.")

        prob = float(self.model.predict_proba(np.array([vec], dtype=float))[0, 1])
        key = ",".join(present)
        combo_info = self.combo_metrics.get(key, {})
        recs = sorted(
            [{"feature": m, **self.recommendations.get(m, {})} for m in missing],
            key=lambda x: x.get("marginal_val_ap_gain", 0.0),
            reverse=True,
        )
        return {
            "transition_probability": round(prob, 4),
            "completeness_pct": round(100.0 * len(present) / len(FEATURES), 1),
            "present_features": present,
            "missing_features": missing,
            "subset_val_ap": combo_info.get("val_ap"),
            "recommendations": recs,
        }
