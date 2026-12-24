"""Phase 21B: Unified Intelligent Propagation Routing (Operational LR + Adaptive HGB)."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from adaptive_ml.predict_adaptive import AdaptivePropagationPredictor, FEATURES
from operational_ml.predict_propagation import OperationalPropagationPredictor


class UnifiedPropagationService:
    """Routes between Operational LR (5/5 features) and Adaptive HGB (1-4 features)."""

    def __init__(self) -> None:
        self.op_pred = OperationalPropagationPredictor()
        self.ad_pred = AdaptivePropagationPredictor()

    def predict(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        present = [f for f in FEATURES if sample.get(f) is not None and math.isfinite(float(sample[f]))]
        missing = [f for f in FEATURES if f not in present]
        ignored = sorted(k for k in sample.keys() if k not in FEATURES)

        if not present:
            return {
                "selected_model": "insufficient_information",
                "transition_score": None,
                "available_features": [],
                "missing_features": missing,
                "ignored_attributes": ignored,
                "completeness_pct": 0.0,
                "validation_metrics": None,
                "recommendations": [{"feature": f, **self.ad_pred.recommendations.get(f, {})} for f in missing],
                "limitations": "No canonical predictive features provided.",
            }

        if len(present) == len(FEATURES):
            res = self.op_pred.predict_transition({f: float(sample[f]) for f in FEATURES})
            return {
                "selected_model": "operational_logistic_regression",
                "transition_score": res["transition_probability"],
                "available_features": present,
                "missing_features": [],
                "ignored_attributes": ignored,
                "completeness_pct": 100.0,
                "validation_metrics": {"test_ap": 0.6155, "test_roc_auc": 0.8455},
                "recommendations": [],
                "limitations": "Uncalibrated model score for 10-minute next-step transition.",
            }

        res = self.ad_pred.predict({f: sample[f] for f in present})
        sub_ap = res.get("subset_val_ap")
        if sub_ap is None or float(sub_ap) < 0.25:
            return {
                "selected_model": "unsupported_combination",
                "transition_score": None,
                "available_features": present,
                "missing_features": missing,
                "ignored_attributes": ignored,
                "completeness_pct": res["completeness_pct"],
                "validation_metrics": {"subset_val_ap": sub_ap},
                "recommendations": res["recommendations"],
                "limitations": f"Subset validation AP ({sub_ap}) below minimum eligibility threshold (0.25).",
            }
        return {
            "selected_model": "adaptive_hist_gradient_boosting",
            "transition_score": res["transition_probability"],
            "available_features": present,
            "missing_features": missing,
            "ignored_attributes": ignored,
            "completeness_pct": res["completeness_pct"],
            "validation_metrics": {"subset_val_ap": res["subset_val_ap"]},
            "recommendations": res["recommendations"],
            "limitations": "Incomplete-feature adaptive score; completeness != accuracy.",
        }
