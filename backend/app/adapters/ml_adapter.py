"""Integration contract and concrete adapter for the deploy_fireline ML engine."""

import json
import sys
import time
from abc import ABC, abstractmethod




from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from app.config import settings
from app.core.exceptions import ContractValidationError, EngineUnavailableError
from app.core.logging import get_logger
from app.schemas.contracts import MLPredictionRequest, MLPredictionResponse

logger = get_logger("fireline.ml_adapter")


class BaseMLEngineAdapter(ABC):
    """Abstract contract for Colab-trained ML models & heuristic vulnerability."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if required ML models and inference package are ready."""

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return availability, loaded .pkl models, and feature_schema.json status."""

    @abstractmethod
    def predict_ignition(self, request: MLPredictionRequest) -> MLPredictionResponse:
        """Predict 64x64 ignition probability grid using ignition_model.pkl."""

    @abstractmethod
    def predict_propagation(self, request: MLPredictionRequest) -> MLPredictionResponse:
        """Predict 64x64 fire propagation probability grid using propagation_model.pkl."""

    @abstractmethod
    def predict_vulnerability(self, request: MLPredictionRequest) -> MLPredictionResponse:
        """Compute 64x64 heuristic risk-and-asset-exposure vulnerability grid."""


class JoblibMLAdapter(BaseMLEngineAdapter):
    """Concrete ML adapter wrapping the trusted local deploy_fireline package."""

    EXPECTED_MODELS = ("ignition", "propagation")

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._predictor: Any = None
        self._risk_fn: Any = None
        self._feature_schema: Dict[str, Any] = {}
        self._load_error: str | None = None
        self.reload_models()

    def reload_models(self) -> None:
        """Load trusted local deploy_fireline models and shared inference functions."""
        self._predictor = None
        self._risk_fn = None
        self._feature_schema.clear()
        self._load_error = None

        deploy_root = self.models_dir.parent
        if not deploy_root.exists():
            self._load_error = f"deploy_fireline directory not found at {deploy_root}"
            return

        schema_path = deploy_root / "feature_schema.json"
        if schema_path.exists():
            try:
                self._feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self._load_error = f"Failed to parse feature_schema.json: {exc}"
                return

        try:
            parent_str = str(deploy_root.parent)
            if parent_str not in sys.path:
                sys.path.insert(0, parent_str)
            from deploy_fireline.predict import FirelinePredictor
            from deploy_fireline.risk_engine import generate_spatial_risk_maps

            self._predictor = FirelinePredictor()
            self._risk_fn = generate_spatial_risk_maps
            logger.info("Loaded deploy_fireline ML engine from %s", deploy_root)
        except Exception as exc:
            self._load_error = f"Failed to load deploy_fireline: {exc}"
            logger.error(self._load_error)

    def is_available(self) -> bool:
        return (
            self._predictor is not None
            and self._risk_fn is not None
            and bool(self._feature_schema)
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.is_available(),
            "loaded_models": list(self.EXPECTED_MODELS) if self._predictor else [],
            "missing_models": [] if self._predictor else list(self.EXPECTED_MODELS),
            "feature_schema_loaded": bool(self._feature_schema),
            "inference_package_ready": self._risk_fn is not None,
            "vulnerability_mode": "heuristic_risk_and_asset_exposure",
            "models_dir": str(self.models_dir),
            "error": self._load_error,
        }

    def _ensure_ready(self, task: str) -> None:
        if not self.is_available():
            raise EngineUnavailableError(
                engine_name=f"ML Engine ({task})",
                reason=self._load_error or "ML engine not ready.",
            )

    def ignition_from_features(self, features: pd.DataFrame) -> np.ndarray:
        """Score a complete input frame without inserting adapter defaults."""
        if not self.is_available():
            raise ValueError("Local ignition model unavailable")
        return self._predictor.predict_ignition(features)

    def _request_to_dataframe(self, request: MLPredictionRequest) -> tuple[pd.DataFrame, Dict[str, float]]:
        """Build 4096-row spatial dataframe + dynamic weather dict from MLPredictionRequest."""
        rows = []
        elev = request.elevation_grid
        veg = request.vegetation_grid
        moist = request.moisture_grid
        fire = request.fire_grid
        assets = request.asset_value_grid

        for r in range(settings.grid_rows):
            for c in range(settings.grid_cols):
                bn = 0
                if fire is not None:
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < settings.grid_rows and 0 <= nc < settings.grid_cols:
                                if fire[nr][nc] == settings.fire_state_encoding.burning:
                                    bn += 1
                rows.append(
                    {
                        "row": r,
                        "col": c,
                        "elevation_m": float(elev[r][c]),
                        "slope_deg": 5.0,
                        "aspect_deg": 180.0,
                        "vegetation_density": float(veg[r][c]),
                        "base_moisture_pct": float(moist[r][c]),
                        "dist_to_road_m": 500.0,
                        "dist_to_settlement_m": 500.0,
                        "canopy_cover": float(veg[r][c]),
                        "fuel_load_kg_m2": 1.0,
                        "burning_neighbors": bn,
                        "lightning_flag": 0,
                        "human_access_index": 0.1,
                        "asset_value": float(assets[r][c]) if assets is not None else 1.0,
                    }
                )

        dynamic = {
            "temperature_c": float(request.weather.temperature_c),
            "relative_humidity_pct": float(request.weather.humidity_pct),
            "wind_speed_ms": float(request.weather.wind_speed_mps),
            "wind_direction_from_deg": float(request.weather.wind_direction_deg),
            "precipitation_mm_10min": float(request.weather.precipitation_mm),
            "dead_fuel_moisture_pct": 10.0,
        }
        return pd.DataFrame(rows), dynamic

    def _run_maps(self, request: MLPredictionRequest):
        static_df, dynamic = self._request_to_dataframe(request)
        fire_arr = np.asarray(request.fire_grid) if request.fire_grid is not None else None
        t0 = time.perf_counter()
        try:
            ign_map, prop_map, vuln_map = self._risk_fn(
                static_df,
                dynamic,
                self._predictor.ign_model,
                self._predictor.spr_model,
                fire_grid=fire_arr,
            )
        except ValueError as exc:
            raise ContractValidationError(str(exc)) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ign_map, prop_map, vuln_map, latency_ms

    def predict_ignition(self, request: MLPredictionRequest) -> MLPredictionResponse:
        self._ensure_ready("ignition")
        ign_map, _, _, latency_ms = self._run_maps(request)
        return MLPredictionResponse(
            task="ignition",
            risk_grid=ign_map.tolist(),
            model_version="deploy_fireline_rf_calibrated_v1",
            metadata={"latency_ms": round(latency_ms, 2), "calibrated": True},
        )

    def predict_propagation(self, request: MLPredictionRequest) -> MLPredictionResponse:
        self._ensure_ready("propagation")
        _, prop_map, _, latency_ms = self._run_maps(request)
        return MLPredictionResponse(
            task="propagation",
            risk_grid=prop_map.tolist(),
            model_version="deploy_fireline_logreg_calibrated_v1",
            metadata={"latency_ms": round(latency_ms, 2), "calibrated": True},
        )

    def predict_vulnerability(self, request: MLPredictionRequest) -> MLPredictionResponse:
        self._ensure_ready("vulnerability")
        _, _, vuln_map, latency_ms = self._run_maps(request)
        return MLPredictionResponse(
            task="vulnerability",
            risk_grid=vuln_map.tolist(),
            model_version="heuristic_asset_exposure_v1",
            metadata={
                "latency_ms": round(latency_ms, 2),
                "calibrated": False,
                "note": "Heuristic risk-and-asset-exposure score, not a calibrated probability.",
            },
        )
