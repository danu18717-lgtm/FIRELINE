"""ML prediction service delegating to the configured ML engine adapter."""

from typing import Any, Dict
from app.adapters.ml_adapter import BaseMLEngineAdapter
from app.schemas.contracts import MLPredictionRequest, MLPredictionResponse


class MLService:
    """Facade for ML ignition, propagation, and vulnerability predictions."""

    def __init__(self, adapter: BaseMLEngineAdapter) -> None:
        self.adapter = adapter

    def status(self) -> Dict[str, Any]:
        return self.adapter.get_status()

    def predict_ignition(self, request: MLPredictionRequest) -> MLPredictionResponse:
        return self.adapter.predict_ignition(request)

    def predict_propagation(self, request: MLPredictionRequest) -> MLPredictionResponse:
        return self.adapter.predict_propagation(request)

    def predict_vulnerability(self, request: MLPredictionRequest) -> MLPredictionResponse:
        return self.adapter.predict_vulnerability(request)
