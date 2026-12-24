
import json
import hashlib
import numpy as np
import torch
import joblib

from pathlib import Path
from scipy.special import logit

from .architectures import (
    FirelineUNetV5,
    FirelineUNetV7
)

from .preprocessing import FirelinePreprocessor


class FirelineV8Engine:

    def __init__(self, package_root=None, device="auto"):

        self.root = (
            Path(package_root)
            if package_root is not None
            else Path(__file__).resolve().parent.parent
        )

        with open(
            self.root / "config/deployment_config.json"
        ) as f:

            self.config = json.load(f)

        self._verify_artifacts()

        # Device selection

        if device == "auto":

            device = (
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):

            raise RuntimeError("CUDA is not available")

        # Model configuration

        self.v5_weight = float(
            self.config["v5_weight"]
        )

        self.v7_weight = float(
            self.config["v7_weight"]
        )

        if (
            self.v5_weight < 0
            or self.v7_weight < 0
            or not np.isclose(
                self.v5_weight + self.v7_weight,
                1.0
            )
        ):

            raise ValueError("Invalid ensemble weights")

        self.thresholds = {
            str(name): float(value)
            for name, value in
            self.config["operating_thresholds"].items()
        }

        if not all(
            np.isfinite(v) and 0 <= v <= 1
            for v in self.thresholds.values()
        ):

            raise ValueError("Invalid operating thresholds")

        self.default_mode = self.config[
            "default_operating_mode"
        ]

        if self.default_mode not in self.thresholds:

            raise ValueError("Default mode is missing")

        # Preprocessing

        self.preprocessor = FirelinePreprocessor(
            self.root /
            "config/preprocessing_config.json"
        )

        # Neural network architectures

        self.v5 = FirelineUNetV5()
        self.v7 = FirelineUNetV7()

        v5_checkpoint = torch.load(
            self.root /
            "models/fireline_v5_weights.pt",
            map_location="cpu",
            weights_only=True
        )

        v7_checkpoint = torch.load(
            self.root /
            "models/fireline_v7_weights.pt",
            map_location="cpu",
            weights_only=True
        )

        self.v5.load_state_dict(
            v5_checkpoint["model_state_dict"],
            strict=True
        )

        self.v7.load_state_dict(
            v7_checkpoint["model_state_dict"],
            strict=True
        )

        self.v5.to(self.device).eval()
        self.v7.to(self.device).eval()

        self.v5.requires_grad_(False)
        self.v7.requires_grad_(False)

        # Load trusted, integrity-checked calibrator

        bundle = joblib.load(
            self.root /
            "models/fireline_v8_calibrator.joblib"
        )

        self.calibration_method = bundle["method"]
        self.calibrator = bundle["calibrator"]
        self.epsilon = float(bundle["epsilon"])

        if self.calibration_method != (
            self.config["calibration_method"]
        ):

            raise ValueError(
                "Calibration configuration mismatch"
            )

    @staticmethod
    def _sha256(path):

        digest = hashlib.sha256()

        with open(path, "rb") as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):

                digest.update(chunk)

        return digest.hexdigest()

    def _verify_artifacts(self):

        with open(
            self.root /
            "reports/architecture_export_report.json"
        ) as f:

            architecture_report = json.load(f)

        for artifact in architecture_report["files"]:

            path = self.root / artifact["path"]

            if self._sha256(path) != artifact["sha256"]:

                raise RuntimeError(
                    f"Artifact integrity failure: {path.name}"
                )

        with open(
            self.root /
            "reports/preprocessing_export_report.json"
        ) as f:

            preprocessing_report = json.load(f)

        preprocessing_path = (
            self.root / "fireline/preprocessing.py"
        )

        if self._sha256(preprocessing_path) != (
            preprocessing_report["preprocessing_sha256"]
        ):

            raise RuntimeError(
                "Preprocessing integrity failure"
            )

        with open(
            self.root /
            "reports/calibration_verification_report.json"
        ) as f:

            calibration_report = json.load(f)

        calibrator_path = (
            self.root /
            "models/fireline_v8_calibrator.joblib"
        )

        if self._sha256(calibrator_path) != (
            calibration_report["calibrator_sha256"]
        ):

            raise RuntimeError(
                "Calibrator integrity failure"
            )

        with open(
            self.root / "config/frozen_model_config.json"
        ) as f:

            frozen = json.load(f)

        original_config_hash = next(
            artifact["sha256"]
            for artifact in frozen["frozen_artifacts"]
            if Path(artifact["path"]).name ==
            "preprocessing_config.json"
        )

        if self._sha256(
            self.root / "config/preprocessing_config.json"
        ) != original_config_hash:

            raise RuntimeError(
                "Normalization configuration integrity failure"
            )

        if (
            float(self.config["v5_weight"]) !=
            float(frozen["v5_weight"])
            or
            float(self.config["v7_weight"]) !=
            float(frozen["v7_weight"])
        ):

            raise RuntimeError("Ensemble weights changed")

        if self.config["operating_thresholds"] != (
            frozen["operating_thresholds"]
        ):

            raise RuntimeError("Operating thresholds changed")

    def calibrate(self, scores):

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if not np.isfinite(scores).all():

            raise ValueError("Nonfinite model scores")

        if np.any((scores < 0) | (scores > 1)):

            raise ValueError("Scores outside [0, 1]")

        shape = scores.shape
        flat = scores.reshape(-1)

        if self.calibration_method == "Isotonic Regression":

            calibrated = self.calibrator.predict(flat)

        elif self.calibration_method == "Platt Scaling":

            transformed = logit(
                np.clip(
                    flat,
                    self.epsilon,
                    1 - self.epsilon
                )
            ).reshape(-1, 1)

            calibrated = (
                self.calibrator.predict_proba(
                    transformed
                )[:, 1]
            )

        elif self.calibration_method == "Uncalibrated":

            calibrated = flat.copy()

        else:

            raise ValueError(
                "Unsupported calibration method"
            )

        calibrated = np.asarray(
            calibrated,
            dtype=np.float32
        ).reshape(shape)

        if not np.isfinite(calibrated).all():

            raise RuntimeError(
                "Invalid calibrated probabilities"
            )

        if np.any(
            (calibrated < 0) | (calibrated > 1)
        ):

            raise RuntimeError(
                "Calibrated probabilities outside [0, 1]"
            )

        return calibrated

    def predict_preprocessed(
        self,
        features,
        mode=None,
        batch_size=16,
        return_components=False
    ):

        mode = (
            self.default_mode
            if mode is None
            else mode
        )

        if mode not in self.thresholds:

            raise ValueError(
                f"Unknown operating mode: {mode}. "
                f"Available modes: {list(self.thresholds)}"
            )

        if not isinstance(batch_size, int) or batch_size < 1:

            raise ValueError(
                "batch_size must be a positive integer"
            )

        X = np.asarray(
            features,
            dtype=np.float32
        )

        if X.ndim == 3:

            X = X[None, ...]

        if (
            X.ndim != 4
            or X.shape[1:] != (19, 64, 64)
            or len(X) == 0
        ):

            raise ValueError(
                "Expected input shape "
                "(19,64,64) or (N,19,64,64)"
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "Input contains nonfinite features"
            )

        raw_batches = []
        v5_batches = []
        v7_batches = []

        with torch.inference_mode():

            for start in range(
                0, len(X), batch_size
            ):

                batch = torch.from_numpy(
                    np.array(
                        X[start:start + batch_size],
                        dtype=np.float32,
                        copy=True
                    )
                ).to(self.device)

                p5 = torch.sigmoid(
                    self.v5(batch)
                )

                p7 = torch.sigmoid(
                    self.v7(batch)
                )

                # Combine float32 component scores in NumPy
                # to match the historical V8 evaluation.

                p5_np = p5.cpu().numpy()
                p7_np = p7.cpu().numpy()

                ensemble = (
                    self.v5_weight * p5_np +
                    self.v7_weight * p7_np
                )

                raw_batches.append(ensemble)

                if return_components:

                    v5_batches.append(p5_np)
                    v7_batches.append(p7_np)

        raw_scores = np.concatenate(
            raw_batches,
            axis=0
        ).astype(np.float32)

        calibrated_scores = self.calibrate(
            raw_scores
        )

        threshold = self.thresholds[mode]

        # Preserve original classification decisions.
        # Never apply raw thresholds to calibrated scores.

        decisions = (
            raw_scores >= threshold
        ).astype(np.uint8)

        result = {
            "raw_score": raw_scores,

            "calibrated_probability":
                calibrated_scores,

            "classification": decisions,

            "operating_mode": mode,

            "raw_threshold": threshold,

            "spatial_resolution_m": 1000,

            "prediction_horizon_hours": 24,

            "task": "next_day_fire_presence",

            "calibration_method":
                self.calibration_method
        }

        if return_components:

            result["v5_score"] = np.concatenate(
                v5_batches,
                axis=0
            )

            result["v7_score"] = np.concatenate(
                v7_batches,
                axis=0
            )

        return result

    def predict_raw(
        self,
        raw,
        mode=None,
        batch_size=16,
        return_components=False
    ):

        # Accept one raw environmental patch or
        # a list of compatible patches.

        patches = (
            [raw]
            if isinstance(raw, dict)
            else list(raw)
        )

        if not patches:

            raise ValueError("No input patches supplied")

        X = np.stack([
            self.preprocessor.transform(
                patch,
                quantize=True
            )
            for patch in patches
        ])

        return self.predict_preprocessed(
            X,
            mode=mode,
            batch_size=batch_size,
            return_components=return_components
        )

    def metadata(self):

        return {
            "model_name": self.config["model_name"],

            "device": str(self.device),

            "input_shape": [19, 64, 64],

            "output_shape": [1, 64, 64],

            "ensemble_weights": {
                "v5": self.v5_weight,
                "v7": self.v7_weight
            },

            "calibration_method":
                self.calibration_method,

            "operating_thresholds":
                self.thresholds.copy(),

            "default_operating_mode":
                self.default_mode,

            "spatial_resolution_m": 1000,

            "prediction_horizon_hours": 24,

            "supports_unconditional_ignition": False,

            "supports_100m_10min_prediction": False,

            "task": "next_day_fire_presence"
        }
