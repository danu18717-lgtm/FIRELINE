"""Phase 19E tests: propagation model artifacts, scenario split isolation, and inference parity."""

import hashlib
import json
from pathlib import Path

from operational_ml.predict_propagation import OperationalPropagationPredictor


def test_operational_ml_artifacts_and_checksums():
    base = Path(__file__).resolve().parent.parent / "operational_ml"
    checksums = json.loads((base / "checksums.json").read_text())
    for fname, expected in checksums.items():
        actual = hashlib.sha256((base / fname).read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {fname}"


def test_scenario_split_has_zero_overlap():
    base = Path(__file__).resolve().parent.parent / "operational_ml"
    manifest = json.loads((base / "split_manifest.json").read_text())
    tr = set(manifest["train_scenarios"])
    va = set(manifest["val_scenarios"])
    te = set(manifest["test_scenarios"])
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)


def test_standalone_propagation_predictor():
    pred = OperationalPropagationPredictor()
    out = pred.predict_transition({
        "fuel_density": 0.85,
        "moisture": 12.0,
        "slope_deg": 15.0,
        "wind_toward_target_ms": 6.0,
        "distance_m": 100.0,
    })
    assert 0.0 <= out["transition_probability"] <= 1.0
    assert isinstance(out["predicted_ignited_next_step"], bool)
