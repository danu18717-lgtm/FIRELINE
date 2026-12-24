
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from fireline.inference import FirelineV8Engine

torch.set_num_threads(2)

engine = FirelineV8Engine(
    package_root=ROOT,
    device="cpu"
)

features = np.zeros(
    (1, 19, 64, 64),
    dtype=np.float32
)

result = engine.predict_preprocessed(
    features,
    mode="Balanced",
    batch_size=1
)

for name in [
    "raw_score",
    "calibrated_probability",
    "classification"
]:

    assert result[name].shape == (1, 1, 64, 64)
    assert np.isfinite(result[name]).all()

assert np.all(
    (result["calibrated_probability"] >= 0)
    &
    (result["calibrated_probability"] <= 1)
)

expected = (
    result["raw_score"] >=
    engine.thresholds["Balanced"]
).astype(np.uint8)

assert np.array_equal(
    expected,
    result["classification"]
)

print("[PASS] Standalone CPU smoke test")
print("[PASS] Model loading")
print("[PASS] Ensemble inference")
print("[PASS] Probability calibration")
print("[PASS] Classification")
