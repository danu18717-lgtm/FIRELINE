"""Firefighting unit specifications, runtime state, and default 6-unit fleet."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UnitSpec:
    """Static operational capabilities and constraints of a firefighting unit."""

    unit_id: str
    unit_type: str                 # "crew", "engine", "helicopter"
    home_row: int
    home_col: int
    speed_cells_per_step: float    # max Euclidean travel per 10-min step
    action_radius: int             # Manhattan/Chebyshev suppression radius (cells)
    extinguish_power: int          # max burning cells extinguished per action
    firebreak_power: int           # max unburned cells converted to NON_FUEL per action
    wet_delta: float               # moisture added inside radius when acting
    max_capacity: int              # actions before mandatory refill/rest cooldown
    cooldown_steps: int            # steps spent cooling down / refilling
    step_cooldown: int = 0         # cooldown after each single action (turnaround)


@dataclass
class UnitRuntime:
    """Mutable operational state of a single unit during one simulation run."""

    spec: UnitSpec
    row: float
    col: float
    remaining_capacity: int
    cooldown_remaining: int = 0
    travel_cells: float = 0.0
    actions_taken: int = 0
    cells_extinguished: int = 0
    firebreaks_cut: int = 0
    cooldown_steps_spent: int = 0
    target: tuple[int, int] | None = None


@dataclass
class FleetTelemetry:
    """Aggregate resource-use metrics accumulated over a single rollout."""

    total_travel_km: float = 0.0
    total_actions: int = 0
    total_cells_extinguished: int = 0
    total_firebreaks_cut: int = 0
    total_cooldown_steps: int = 0
    per_unit: list[dict] = field(default_factory=list)


def default_fleet() -> list[UnitSpec]:
    """Synthetic 6-unit fleet matching the project plan: 3 crews, 2 engines, 1 helicopter."""
    return [
        UnitSpec(
            unit_id="crew-1",
            unit_type="crew",
            home_row=50,
            home_col=16,
            speed_cells_per_step=2.0,
            action_radius=1,
            extinguish_power=2,
            firebreak_power=2,
            wet_delta=0.05,
            max_capacity=6,
            cooldown_steps=2,
            step_cooldown=0,
        ),
        UnitSpec(
            unit_id="crew-2",
            unit_type="crew",
            home_row=48,
            home_col=20,
            speed_cells_per_step=2.0,
            action_radius=1,
            extinguish_power=2,
            firebreak_power=2,
            wet_delta=0.05,
            max_capacity=6,
            cooldown_steps=2,
            step_cooldown=0,
        ),
        UnitSpec(
            unit_id="crew-3",
            unit_type="crew",
            home_row=18,
            home_col=18,
            speed_cells_per_step=2.0,
            action_radius=1,
            extinguish_power=2,
            firebreak_power=2,
            wet_delta=0.05,
            max_capacity=6,
            cooldown_steps=2,
            step_cooldown=0,
        ),
        UnitSpec(
            unit_id="engine-1",
            unit_type="engine",
            home_row=52,
            home_col=18,
            speed_cells_per_step=4.0,
            action_radius=1,
            extinguish_power=4,
            firebreak_power=0,
            wet_delta=0.18,
            max_capacity=5,
            cooldown_steps=3,
            step_cooldown=0,
        ),
        UnitSpec(
            unit_id="engine-2",
            unit_type="engine",
            home_row=32,
            home_col=8,
            speed_cells_per_step=4.0,
            action_radius=1,
            extinguish_power=4,
            firebreak_power=0,
            wet_delta=0.18,
            max_capacity=5,
            cooldown_steps=3,
            step_cooldown=0,
        ),
        UnitSpec(
            unit_id="heli-1",
            unit_type="helicopter",
            home_row=54,
            home_col=12,
            speed_cells_per_step=9.0,
            action_radius=2,
            extinguish_power=7,
            firebreak_power=0,
            wet_delta=0.25,
            max_capacity=3,
            cooldown_steps=4,
            step_cooldown=1,
        ),
    ]
