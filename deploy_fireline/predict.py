import os
import pickle
import numpy as np

try:
    from .feature_engineering import feature_engineering
except ImportError:
    from feature_engineering import feature_engineering


class FirelinePredictor:
    """Loads trusted local calibrated ML models and runs validated inference."""

    def __init__(self):
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(curr_dir, "models", "ignition_model.pkl"), "rb") as f:
            self.ign_model = pickle.load(f)
        with open(os.path.join(curr_dir, "models", "propagation_model.pkl"), "rb") as f:
            self.spr_model = pickle.load(f)

    def predict_ignition(self, df):
        feats = feature_engineering(df, is_spread=False)
        probs = np.asarray(self.ign_model.predict_proba(feats)[:, 1], dtype=float)
        if not np.all(np.isfinite(probs)):
            raise ValueError("Non-finite ignition probabilities produced.")
        return np.clip(probs, 0.0, 1.0)

    def predict_propagation(self, df):
        feats = feature_engineering(df, is_spread=True)
        probs = np.asarray(self.spr_model.predict_proba(feats)[:, 1], dtype=float)
        if not np.all(np.isfinite(probs)):
            raise ValueError("Non-finite propagation probabilities produced.")
        return np.clip(probs, 0.0, 1.0)
