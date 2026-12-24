"""Dependency container for FIRELINE services and adapters."""

from app.adapters.ml_adapter import JoblibMLAdapter
from app.adapters.simulation_adapter import TeammateSimulationAdapter
from app.config import BASE_DIR, settings
from app.services.ai_ignition_service import AIIgnitionService
from app.services.dataset_service import DatasetService
from app.services.metrics_service import MetricsService
from app.services.ml_service import MLService
from app.services.regional_forecasting_service import RegionalForecastingService
from app.services.regional_intelligence_service import RegionalIntelligenceService
from app.services.simulation_service import SimulationService

ml_adapter = JoblibMLAdapter(models_dir=BASE_DIR.parent / "deploy_fireline" / "models")
simulation_adapter = TeammateSimulationAdapter()

dataset_service = DatasetService(data_dir=settings.data_dir)
ml_service = MLService(adapter=ml_adapter)
simulation_service = SimulationService(adapter=simulation_adapter)
metrics_service = MetricsService(simulation_service=simulation_service)
regional_intelligence_service = RegionalIntelligenceService()
regional_forecasting_service = RegionalForecastingService()
ai_ignition_service = AIIgnitionService()
