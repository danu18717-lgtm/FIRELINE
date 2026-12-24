"""Simulation service delegating to the configured physics & multi-agent adapter."""

from typing import Any, Dict, List, Optional
from app.adapters.simulation_adapter import BaseSimulationEngineAdapter
from app.schemas.contracts import (
    ContainmentAction,
    SimulationInitRequest,
    SimulationState,
    WeatherInput,
)


class SimulationService:
    """Facade for wildfire simulation lifecycle and containment actions."""

    def __init__(self, adapter: BaseSimulationEngineAdapter) -> None:
        self.adapter = adapter

    def status(self) -> Dict[str, Any]:
        return self.adapter.get_status()

    def initialize(self, request: SimulationInitRequest) -> SimulationState:
        return self.adapter.initialize(request)

    def step(
        self, steps: int = 1, weather_override: Optional[WeatherInput] = None
    ) -> SimulationState:
        return self.adapter.step(steps=steps, weather_override=weather_override)

    def reset(self) -> SimulationState:
        return self.adapter.reset()

    def apply_containment_actions(
        self, actions: List[ContainmentAction]
    ) -> SimulationState:
        return self.adapter.apply_containment_actions(actions)

    def get_state(self) -> SimulationState:
        return self.adapter.get_state()
