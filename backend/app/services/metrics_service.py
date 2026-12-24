"""Metrics service for baseline vs optimised wildfire simulation comparisons."""

from app.core.exceptions import EngineUnavailableError
from app.schemas.contracts import (
    BaselineVsOptimisedRequest,
    BaselineVsOptimisedResponse,
)
from app.services.simulation_service import SimulationService


class MetricsService:
    """Computes reproducible baseline vs optimised comparisons via SimulationService."""

    def __init__(self, simulation_service: SimulationService) -> None:
        self.simulation_service = simulation_service

    def compare_baseline_vs_optimised(
        self, request: BaselineVsOptimisedRequest
    ) -> BaselineVsOptimisedResponse:
        """Run baseline and optimised episodes with identical initial conditions & seed."""
        if not self.simulation_service.adapter.is_available():
            raise EngineUnavailableError(
                engine_name="Simulation Engine",
                reason="Cannot run baseline vs optimised comparison without an active simulation engine.",
            )

        # 1. Baseline run (no containment actions)
        self.simulation_service.initialize(request.init_config)
        baseline_state = self.simulation_service.step(steps=request.horizon_steps)

        # 2. Optimised run (identical initial conditions, seed, weather, and horizon)
        self.simulation_service.initialize(request.init_config)
        if request.optimised_actions:
            self.simulation_service.apply_containment_actions(request.optimised_actions)
        optimised_state = self.simulation_service.step(steps=request.horizon_steps)

        area_saved = (
            baseline_state.metrics.burned_area_ha
            - optimised_state.metrics.burned_area_ha
        )
        containment_improvement = (
            optimised_state.metrics.containment_rate
            - baseline_state.metrics.containment_rate
        )

        return BaselineVsOptimisedResponse(
            random_seed=request.init_config.random_seed,
            horizon_steps=request.horizon_steps,
            baseline_metrics=baseline_state.metrics,
            optimised_metrics=optimised_state.metrics,
            area_saved_ha=area_saved,
            containment_improvement=containment_improvement,
        )
