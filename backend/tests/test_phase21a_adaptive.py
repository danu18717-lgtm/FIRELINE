"""Phase 21A tests: adaptive propagation model, incomplete features, and artifact checksums."""

import hashlib
import json
from pathlib import Path
import pytest

from adaptive_ml.predict_adaptive import AdaptivePropagationPredictor


def test_adaptive_ml_checksums():
    base = Path(__file__).resolve().parent.parent / "adaptive_ml"
    checksums = json.loads((base / "checksums.json").read_text())
    for fname, expected in checksums.items():
        actual = hashlib.sha256((base / fname).read_bytes()).hexdigest()
        assert actual == expected


def test_adaptive_predictor_complete_incomplete_and_extra_attrs():
    pred = AdaptivePropagationPredictor()
    # Complete + extra irrelevant attributes
    out_full = pred.predict({
        "fuel_density": 0.8,
        "moisture": 15.0,
        "slope_deg": 10.0,
        "wind_toward_target_ms": 5.0,
        "distance_m": 100.0,
        "irrelevant_col": 999,
    })
    assert out_full["completeness_pct"] == 100.0
    assert out_full["missing_features"] == []
    assert 0.0 <= out_full["transition_probability"] <= 1.0

    # Incomplete (missing moisture and slope_deg)
    out_part = pred.predict({"fuel_density": 0.8, "wind_toward_target_ms": 5.0, "distance_m": 100.0})
    assert out_part["completeness_pct"] == 60.0
    assert set(out_part["missing_features"]) == {"moisture", "slope_deg"}
    assert len(out_part["recommendations"]) == 2

    # Empty input rejected
    with pytest.raises(ValueError):
        pred.predict({"irrelevant_col": 1})
