"""Integration contract and adapter for the external physics-based simulation engine."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from app.core.exceptions import EngineUnavailableError
from app.schemas.contracts import (
    ContainmentAction,
    SimulationInitRequest,
    SimulationState,
    WeatherInput,
)


class BaseSimulationEngineAdapter(ABC):
    """Abstract contract for the independently developed simulation & multi-agent engine."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the simulation engine is integrated and ready."""

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return availability and engine metadata."""

    @abstractmethod
    def initialize(self, request: SimulationInitRequest) -> SimulationState:
        """Initialize a new simulation episode."""

    @abstractmethod
    def step(
        self, steps: int = 1, weather_override: Optional[WeatherInput] = None
    ) -> SimulationState:
        """Advance the simulation by `steps` (each step = 10 minutes)."""

    @abstractmethod
    def reset(self) -> SimulationState:
        """Reset the simulation to its initial state with the same seed."""

    @abstractmethod
    def apply_containment_actions(
        self, actions: List[ContainmentAction]
    ) -> SimulationState:
        """Apply multi-agent containment actions to the active simulation."""

    @abstractmethod
    def get_state(self) -> SimulationState:
        """Return the current SimulationState."""


class UnboundSimulationAdapter(BaseSimulationEngineAdapter):
    """Placeholder adapter used until the teammate's simulation engine is plugged in."""

    def __init__(self, reason: str = "Physics & multi-agent simulation engine not yet integrated.") -> None:
        self._reason = reason

    def is_available(self) -> bool:
        return False

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": False,
            "reason": self._reason,
        }

    def _raise_unavailable(self) -> None:
        raise EngineUnavailableError(
            engine_name="Simulation Engine",
            reason=self._reason,
        )

    def initialize(self, request: SimulationInitRequest) -> SimulationState:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def step(
        self, steps: int = 1, weather_override: Optional[WeatherInput] = None
    ) -> SimulationState:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def reset(self) -> SimulationState:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def apply_containment_actions(
        self, actions: List[ContainmentAction]
    ) -> SimulationState:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def get_state(self) -> SimulationState:
        self._raise_unavailable()
        raise AssertionError("unreachable")


import sys
import time
from pathlib import Path
import numpy as np
from app.config import BASE_DIR, settings
from app.schemas.contracts import AgentState, SimulationMetrics


class TeammateSimulationAdapter(BaseSimulationEngineAdapter):
    """Concrete adapter wrapping the teammate's stochastic 8-neighbour CA engine in simulation/."""

    def __init__(self) -> None:
        sim_root = BASE_DIR.parent / "simulation"
        if str(sim_root) not in sys.path:
            sys.path.insert(0, str(sim_root))

        from sim.spread import make_initial_state, step as sim_step
        from sim.types import CellState, SimParams, StaticLayers, SuppressionAction, WeatherStep

        self._make_initial_state = make_initial_state
        self._sim_step = sim_step
        self._CellState = CellState
        self._SimParams = SimParams
        self._StaticLayers = StaticLayers
        self._SuppressionAction = SuppressionAction
        self._WeatherStep = WeatherStep

        self._init_request: Optional[SimulationInitRequest] = None
        self._static: Any = None
        self._params = SimParams()
        self._state: Any = None
        self._rng: Optional[np.random.Generator] = None
        self._weather: Optional[WeatherInput] = None
        self._agents: List[AgentState] = []
        self._pending_actions: List[ContainmentAction] = []
        self._applied_actions: List[ContainmentAction] = []
        self._last_latency_ms: float = 0.0
        self._containment_step: Optional[int] = None
        self._total_travel_m: float = 0.0
        self._dispatch_cycles: int = 0
        self._ml_inference_calls: int = 0
        self._strategy: str = "optimised"

    def is_available(self) -> bool:
        return True

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": True,
            "engine": "simulation.sim (stochastic 8-neighbour CA)",
            "active": self._state is not None,
            "step": int(self._state.step_idx) if self._state is not None else 0,
        }

    def _to_weather_step(self, w: WeatherInput) -> Any:
        return self._WeatherStep(
            wind_speed_kmh=float(w.wind_speed_mps) * 3.6,
            wind_dir_from_deg=float(w.wind_direction_deg),
            rain_mm_hr=float(w.precipitation_mm) * 6.0,
            temp_c=float(w.temperature_c),
            rh_pct=float(w.humidity_pct),
        )

    def initialize(self, request: SimulationInitRequest) -> SimulationState:
        self._init_request = request
        self._weather = request.weather
        self._agents = [a.model_copy(deep=True) for a in request.agents]
        self._pending_actions.clear()
        self._applied_actions.clear()

        elev = np.asarray(request.elevation_grid, dtype=np.float32)
        veg = np.clip(np.asarray(request.vegetation_grid, dtype=np.float32), 0.0, 1.0)
        moist = np.asarray(request.moisture_grid, dtype=np.float32)
        if moist.max() > 1.0:
            moist = moist / 100.0
        moist = np.clip(moist, 0.0, 1.0)

        fire_arr = np.asarray(request.fire_grid, dtype=int)
        non_fuel_mask = fire_arr == self._CellState.NON_FUEL
        fuel_factor = np.where(non_fuel_mask, 0.0, 1.0).astype(np.float32)

        self._static = self._StaticLayers(
            elevation_m=elev,
            fuel_factor=fuel_factor,
            vegetation_density=veg,
            base_moisture=moist,
            non_fuel_mask=non_fuel_mask,
        )

        ign_coords = list(zip(*np.where(fire_arr == self._CellState.BURNING)))
        self._state = self._make_initial_state(
            self._static,
            ignition_cells=ign_coords,
        )
        self._rng = np.random.default_rng(request.random_seed)
        self._last_latency_ms = 0.0
        self._containment_step = None
        self._total_travel_m = 0.0
        self._dispatch_cycles = 0
        self._ml_inference_calls = 0
        return self.get_state()

    def step(
        self, steps: int = 1, weather_override: Optional[WeatherInput] = None
    ) -> SimulationState:
        if self._state is None or self._static is None or self._rng is None:
            raise EngineUnavailableError("Simulation Engine", "Simulation not initialized.")

        if weather_override is not None:
            self._weather = weather_override

        w_step = self._to_weather_step(self._weather)  # type: ignore[arg-type]
        t0 = time.perf_counter()

        for _ in range(steps):
            if self._agents and not self._pending_actions:
                self._run_closed_loop_agent_step()
            suppression = self._build_suppression_action()
            self._state, _info = self._sim_step(
                self._state,
                self._static,
                w_step,
                self._rng,
                params=self._params,
                actions=suppression,
            )
            burning_now = int(np.sum(self._state.grid == self._CellState.BURNING))
            if burning_now == 0 and self._containment_step is None and int(self._state.step_idx) > 0:
                self._containment_step = int(self._state.step_idx)

        self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return self.get_state()

    def _run_closed_loop_agent_step(self) -> None:
        if self._strategy == "none":
            return
        from app.services.dispatch_service import MultiAgentDispatchService
        from app.services.pathfinding import move_agent_step
        import math

        dispatch = MultiAgentDispatchService()
        fire_list = self._state.grid.astype(int).tolist()
        prop_map = None
        vuln_map = None

        if self._strategy in ("optimised", "hybrid"):
            from app.api.dependencies import ml_adapter
            from app.schemas.contracts import MLPredictionRequest

            if not ml_adapter.is_available():
                raise EngineUnavailableError(
                    "ML Engine",
                    "Optimised closed-loop dispatch requires an active ML engine.",
                )
            ml_req = MLPredictionRequest(
                elevation_grid=self._init_request.elevation_grid,
                vegetation_grid=self._init_request.vegetation_grid,
                moisture_grid=self._init_request.moisture_grid,
                fire_grid=fire_list,
                weather=self._weather,
            )
            prop_map = ml_adapter.predict_propagation(ml_req).risk_grid
            vuln_map = ml_adapter.predict_vulnerability(ml_req).risk_grid
            self._ml_inference_calls += 2

        if self._strategy == "hybrid":
            targets = dispatch.select_targets_hybrid(
                self._agents,
                fire_list,
                propagation_map=prop_map,
                vulnerability_map=vuln_map,
            )
        elif self._strategy == "regional_priority":
            from app.api.dependencies import regional_intelligence_service
            targets = dispatch.select_targets_regional_priority(
                self._agents,
                fire_list,
                regional_units=regional_intelligence_service.get_snapshot().get("units", []),
                propagation_map=prop_map,
            )
        else:
            targets = dispatch.select_targets(
                self._agents,
                fire_list,
                propagation_map=prop_map,
                vulnerability_map=vuln_map,
                strategy=self._strategy,
            )
        self._dispatch_cycles += 1
        target_by_agent = {t.agent_id: t for t in targets if t.agent_id}

        for ag in self._agents:
            cd = int(ag.metadata.get("cooldown_remaining", 0))
            if cd > 0:
                ag.metadata["cooldown_remaining"] = cd - 1
                ag.status = "cooldown" if cd - 1 > 0 else "available"
                continue
            if ag.capacity <= 0:
                ag.status = "depleted"
                continue

            act = target_by_agent.get(ag.agent_id)
            if act is None:
                continue

            speed = float(ag.metadata.get("speed_cells_per_step", 1.0))
            new_pos, moved_m = move_agent_step(
                (ag.row, ag.col),
                (act.target_row, act.target_col),
                ag.agent_type,
                speed,
                self._state.grid,
                non_fuel_mask=self._static.non_fuel_mask,
            )
            ag.row, ag.col = new_pos
            self._total_travel_m += moved_m

            op_range = float(ag.metadata.get("suppression_radius_cells", 1.0))
            dist_to_target = math.hypot(act.target_row - ag.row, act.target_col - ag.col)
            if dist_to_target <= op_range + 1e-6:
                self._pending_actions.append(act)
                ag.capacity = max(0.0, ag.capacity - 0.1)
                cooldown_steps = int(ag.metadata.get("cooldown_steps", 0))
                if cooldown_steps > 0:
                    ag.metadata["cooldown_remaining"] = cooldown_steps
                    ag.status = "cooldown"

    def _build_suppression_action(self) -> Any:
        if not self._pending_actions:
            return None
        ext_mask = np.zeros((settings.grid_rows, settings.grid_cols), dtype=bool)
        fb_mask = np.zeros((settings.grid_rows, settings.grid_cols), dtype=bool)
        for act in self._pending_actions:
            r0 = max(0, act.target_row - act.radius_cells + 1)
            r1 = min(settings.grid_rows, act.target_row + act.radius_cells)
            c0 = max(0, act.target_col - act.radius_cells + 1)
            c1 = min(settings.grid_cols, act.target_col + act.radius_cells)
            if act.action_type == "firebreak":
                fb_mask[r0:r1, c0:c1] = True
            else:
                ext_mask[r0:r1, c0:c1] = True
            self._applied_actions.append(act)
        self._pending_actions.clear()
        return self._SuppressionAction(extinguish_mask=ext_mask, firebreak_mask=fb_mask)

    def reset(self) -> SimulationState:
        if self._init_request is None:
            raise EngineUnavailableError("Simulation Engine", "No initial configuration to reset.")
        return self.initialize(self._init_request)

    def apply_containment_actions(
        self, actions: List[ContainmentAction]
    ) -> SimulationState:
        if self._state is None:
            raise EngineUnavailableError("Simulation Engine", "Simulation not initialized.")
        self._pending_actions.extend(actions)
        return self.get_state()

    def get_state(self) -> SimulationState:
        if self._state is None or self._weather is None or self._init_request is None:
            raise EngineUnavailableError("Simulation Engine", "Simulation not initialized.")

        grid = self._state.grid
        burning = int(np.sum(grid == self._CellState.BURNING))
        burnt = int(np.sum(grid == self._CellState.BURNT))
        non_fuel = int(np.sum(grid == self._CellState.NON_FUEL))
        total_affected = burning + burnt
        steps_elapsed = int(self._state.step_idx)
        containment_rate = 1.0 if (burning == 0 and steps_elapsed > 0) else 0.0

        metrics = SimulationMetrics(
            burned_area_ha=float(total_affected),
            active_fire_cells=burning,
            contained_cells=non_fuel,
            containment_rate=containment_rate,
            steps_elapsed=steps_elapsed,
            elapsed_minutes=steps_elapsed * settings.step_duration_minutes,
            containment_time_minutes=(
                self._containment_step * settings.step_duration_minutes
                if self._containment_step is not None
                else None
            ),
            agent_travel_distance_cells=round(self._total_travel_m / settings.cell_size_meters, 2),
            computational_latency_ms=round(self._last_latency_ms, 2),
            custom_metrics={
                "dispatch_cycles": float(self._dispatch_cycles),
                "ml_inference_calls": float(self._ml_inference_calls),
            },
        )

        return SimulationState(
            simulation_step=steps_elapsed,
            random_seed=self._init_request.random_seed,
            fire_grid=grid.astype(int).tolist(),
            elevation_grid=self._init_request.elevation_grid,
            vegetation_grid=self._init_request.vegetation_grid,
            moisture_grid=self._init_request.moisture_grid,
            weather=self._weather,
            agents=self._agents,
            containment_actions=self._applied_actions,
            metrics=metrics,
        )
