"""Standalone inference interface for the Phase 19E operational propagation model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]


class OperationalPropagationPredictor:
    """Loads frozen Phase 19E artifacts and predicts next-step transition probabilities."""

    def __init__(self, model_dir: Path | None = None) -> None:
        base = model_dir or Path(__file__).resolve().parent
        self.model = joblib.load(base / "model.joblib")
        self.thresholds = json.loads((base / "thresholds.json").read_text())

    def predict_transition(self, sample: Dict[str, float], mode: str = "balanced") -> Dict[str, Any]:
        """Validate 5 operational features and return transition probability + binary decision."""
        vec: List[float] = []
        ood_warnings: List[str] = []
        for f in FEATURES:
            if f not in sample or sample[f] is None:
                raise ValueError(f"Missing required feature: {f}")
            val = float(sample[f])
            if f == "fuel_density" and not (0.0 <= val <= 1.0):
                ood_warnings.append(f"fuel_density={val} outside [0, 1]")
            if f == "distance_m" and val <= 0.0:
                raise ValueError(f"Invalid distance_m={val}; must be > 0")
            vec.append(val)

        prob = float(self.model.predict_proba(np.array([vec], dtype=float))[0, 1])
        th = float(self.thresholds.get(mode, self.thresholds["balanced"]))
        return {
            "transition_probability": round(prob, 4),
            "threshold": th,
            "mode": mode,
            "predicted_ignited_next_step": prob >= th,
            "ood_warnings": ood_warnings,
        }
