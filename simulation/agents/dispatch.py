"""Dispatch policies for multi-agent wildfire containment.

Policies share the exact same fleet, movement constraints, capacities, and
cooldowns so baseline-vs-optimised comparisons remain strictly fair.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from sim.types import CELL_SIZE_M, CellState, SimState, StaticLayers, SuppressionAction, WeatherStep

from .units import FleetTelemetry, UnitRuntime, UnitSpec, default_fleet


def _move_towards(unit: UnitRuntime, target_r: float, target_c: float) -> float:
    """Move unit toward target up to its speed_cells_per_step. Returns distance moved."""
    dr = target_r - unit.row
    dc = target_c - unit.col
    dist = float(np.hypot(dr, dc))
    if dist < 1e-6:
        return 0.0
    step_dist = min(dist, unit.spec.speed_cells_per_step)
    scale = step_dist / dist
    unit.row += dr * scale
    unit.col += dc * scale
    unit.travel_cells += step_dist
    return step_dist


def _wind_toward_unit_vector(wind_dir_from_deg: float) -> tuple[float, float]:
    """Return unit vector (drow, dcol) pointing in the direction wind blows TOWARD."""
    toward_rad = np.deg2rad((wind_dir_from_deg + 180.0) % 360.0)
    east = float(np.sin(toward_rad))
    north = float(np.cos(toward_rad))
    return -north, east  # row increases southward


class BaseDispatchPolicy(ABC):
    """Base class managing unit state, cooldowns, suppression masks, and telemetry."""

    name: str = "base"

    def __init__(self, fleet: Optional[list[UnitSpec]] = None) -> None:
        self._fleet_specs = list(fleet) if fleet is not None else default_fleet()
        self.units: list[UnitRuntime] = []
        self.reset()

    def reset(self) -> None:
        self.units = [
            UnitRuntime(
                spec=s,
                row=float(s.home_row),
                col=float(s.home_col),
                remaining_capacity=s.max_capacity,
            )
            for s in self._fleet_specs
        ]

    @property
    def telemetry(self) -> FleetTelemetry:
        per_unit = [
            {
                "unit_id": u.spec.unit_id,
                "unit_type": u.spec.unit_type,
                "travel_km": round(u.travel_cells * CELL_SIZE_M / 1000.0, 3),
                "actions_taken": u.actions_taken,
                "cells_extinguished": u.cells_extinguished,
                "firebreaks_cut": u.firebreaks_cut,
                "cooldown_steps_spent": u.cooldown_steps_spent,
            }
            for u in self.units
        ]
        return FleetTelemetry(
            total_travel_km=float(sum(u.travel_cells for u in self.units) * CELL_SIZE_M / 1000.0),
            total_actions=int(sum(u.actions_taken for u in self.units)),
            total_cells_extinguished=int(sum(u.cells_extinguished for u in self.units)),
            total_firebreaks_cut=int(sum(u.firebreaks_cut for u in self.units)),
            total_cooldown_steps=int(sum(u.cooldown_steps_spent for u in self.units)),
            per_unit=per_unit,
        )

    def unit_positions(self) -> list[dict]:
        """Snapshot of unit coordinates & status for visual replay."""
        return [
            {
                "id": u.spec.unit_id,
                "type": u.spec.unit_type,
                "row": round(u.row, 2),
                "col": round(u.col, 2),
                "cooldown": u.cooldown_remaining,
                "capacity": u.remaining_capacity,
                "target": list(u.target) if u.target is not None else None,
            }
            for u in self.units
        ]

    @abstractmethod
    def _select_targets(
        self,
        ready_units: list[UnitRuntime],
        burning_rc: np.ndarray,
        state: SimState,
        static: StaticLayers,
        weather: WeatherStep,
    ) -> dict[str, tuple[int, int]]:
        """Return mapping unit_id -> (row, col) target cell."""

    def _has_burning_nearby(
        self,
        unit: UnitRuntime,
        state: SimState,
        ext_mask: np.ndarray,
    ) -> bool:
        if unit.spec.extinguish_power <= 0:
            return False
        h, w = state.shape
        ur, uc = int(round(unit.row)), int(round(unit.col))
        rad = unit.spec.action_radius
        r0, r1 = max(0, ur - rad), min(h, ur + rad + 1)
        c0, c1 = max(0, uc - rad), min(w, uc + rad + 1)
        local = (state.grid[r0:r1, c0:c1] == CellState.BURNING) & (~ext_mask[r0:r1, c0:c1])
        return bool(np.any(local))

    def _apply_unit_action(
        self,
        unit: UnitRuntime,
        state: SimState,
        static: StaticLayers,
        weather: WeatherStep,
        ext_mask: np.ndarray,
        fb_mask: np.ndarray,
        wet_mask: np.ndarray,
    ) -> None:
        h, w = state.shape
        ur = int(round(unit.row))
        uc = int(round(unit.col))
        rad = unit.spec.action_radius
        r0, r1 = max(0, ur - rad), min(h, ur + rad + 1)
        c0, c1 = max(0, uc - rad), min(w, uc + rad + 1)

        local_grid = state.grid[r0:r1, c0:c1]
        local_burn = (local_grid == CellState.BURNING) & (~ext_mask[r0:r1, c0:c1])
        br, bc = np.where(local_burn)
        acted = False

        if len(br) > 0 and unit.spec.extinguish_power > 0:
            # Prefer highest asset_value or closest burning cells inside action radius.
            abs_r = br + r0
            abs_c = bc + c0
            local_scores = (
                static.asset_value[abs_r, abs_c]
                - 0.1 * np.hypot(abs_r - unit.row, abs_c - unit.col)
            )
            order = np.argsort(-local_scores)[: unit.spec.extinguish_power]
            chosen_r = abs_r[order]
            chosen_c = abs_c[order]
            ext_mask[chosen_r, chosen_c] = True
            unit.cells_extinguished += len(order)
            acted = True

        # Crews can also cut firebreaks on unburned cells ahead of the fire.
        if unit.spec.firebreak_power > 0:
            local_unburned = (local_grid == CellState.UNBURNED) & (~fb_mask[r0:r1, c0:c1])
            ur_arr, uc_arr = np.where(local_unburned)
            if len(ur_arr) > 0:
                abs_ur = ur_arr + r0
                abs_uc = uc_arr + c0
                wdr, wdc = _wind_toward_unit_vector(weather.wind_dir_from_deg)
                # Prefer downwind edge relative to the unit's position.
                proj = (abs_ur - unit.row) * wdr + (abs_uc - unit.col) * wdc
                order = np.argsort(-proj)[: unit.spec.firebreak_power]
                fb_mask[abs_ur[order], abs_uc[order]] = True
                unit.firebreaks_cut += len(order)
                acted = True

        if acted:
            if unit.spec.wet_delta > 0.0:
                wet_mask[r0:r1, c0:c1] += unit.spec.wet_delta
            unit.actions_taken += 1
            unit.remaining_capacity -= 1
            if unit.remaining_capacity <= 0:
                unit.cooldown_remaining = unit.spec.cooldown_steps
                unit.remaining_capacity = unit.spec.max_capacity
            elif unit.spec.step_cooldown > 0:
                unit.cooldown_remaining = unit.spec.step_cooldown

    def __call__(
        self,
        state: SimState,
        static: StaticLayers,
        weather: WeatherStep,
        step_idx: int,
    ) -> Optional[SuppressionAction]:
        del step_idx
        burning_rc = np.argwhere(state.grid == CellState.BURNING)
        if len(burning_rc) == 0:
            return None

        ready_units: list[UnitRuntime] = []
        for u in self.units:
            if u.cooldown_remaining > 0:
                u.cooldown_remaining -= 1
                u.cooldown_steps_spent += 1
            else:
                ready_units.append(u)

        if not ready_units:
            return None

        targets = self._select_targets(ready_units, burning_rc, state, static, weather)
        ext_mask = np.zeros(state.shape, dtype=bool)
        fb_mask = np.zeros(state.shape, dtype=bool)
        wet_mask = np.zeros(state.shape, dtype=np.float32)

        for u in ready_units:
            tgt = targets.get(u.spec.unit_id)
            u.target = tgt
            if tgt is None:
                continue
            _move_towards(u, float(tgt[0]), float(tgt[1]))
            dist_to_target = float(np.hypot(u.row - tgt[0], u.col - tgt[1]))
            if dist_to_target <= max(1.0, float(u.spec.action_radius) + 0.5):
                self._apply_unit_action(u, state, static, weather, ext_mask, fb_mask, wet_mask)
            elif self._has_burning_nearby(u, state, ext_mask):
                # Opportunistic en-route suppression: never walk past active fire idle.
                self._apply_unit_action(u, state, static, weather, ext_mask, fb_mask, wet_mask)

        return SuppressionAction(
            extinguish_mask=ext_mask if np.any(ext_mask) else None,
            firebreak_mask=fb_mask if np.any(fb_mask) else None,
            wet_mask=wet_mask if np.any(wet_mask > 0.0) else None,
        )


class NoActionPolicy(BaseDispatchPolicy):
    """Uncontrolled reference policy (zero suppression)."""

    name = "no_action"

    def _select_targets(self, ready_units, burning_rc, state, static, weather):
        return {}

    def __call__(self, state, static, weather, step_idx):
        return None


class NearestFirePolicy(BaseDispatchPolicy):
    """Simple baseline: each ready unit moves independently to the nearest burning cell."""

    name = "nearest_fire"

    def _select_targets(
        self,
        ready_units: list[UnitRuntime],
        burning_rc: np.ndarray,
        state: SimState,
        static: StaticLayers,
        weather: WeatherStep,
    ) -> dict[str, tuple[int, int]]:
        del state, static, weather
        targets: dict[str, tuple[int, int]] = {}
        for u in ready_units:
            dists = np.hypot(burning_rc[:, 0] - u.row, burning_rc[:, 1] - u.col)
            idx = int(np.argmin(dists))
            targets[u.spec.unit_id] = (int(burning_rc[idx, 0]), int(burning_rc[idx, 1]))
        return targets


class RiskWeightedPolicy(BaseDispatchPolicy):
    """Coordinated heuristic optimiser prioritizing downwind head-of-fire & assets.

    Key advantages over NearestFirePolicy:
    - Scores active fire cells by downwind alignment (wind head), nearby unburned
      fuel threat, and proximity to high-value assets.
    - Deconflicts units with a spatial repulsion penalty so the fleet flanks and
      contains multiple sectors of the fireline instead of clustering.
    """

    name = "risk_weighted"

    def __init__(
        self,
        fleet: Optional[list[UnitSpec]] = None,
        wind_weight: float = 1.8,
        asset_weight: float = 2.4,
        distance_weight: float = 0.65,
        deconflict_radius: float = 4.0,
        deconflict_penalty: float = 1.6,
        stickiness_bonus: float = 0.9,
    ) -> None:
        super().__init__(fleet=fleet)
        self.wind_weight = wind_weight
        self.asset_weight = asset_weight
        self.distance_weight = distance_weight
        self.deconflict_radius = deconflict_radius
        self.deconflict_penalty = deconflict_penalty
        self.stickiness_bonus = stickiness_bonus

    def _select_targets(
        self,
        ready_units: list[UnitRuntime],
        burning_rc: np.ndarray,
        state: SimState,
        static: StaticLayers,
        weather: WeatherStep,
    ) -> dict[str, tuple[int, int]]:
        del state
        br = burning_rc[:, 0].astype(np.float64)
        bc = burning_rc[:, 1].astype(np.float64)

        centroid_r = float(np.mean(br))
        centroid_c = float(np.mean(bc))
        wdr, wdc = _wind_toward_unit_vector(weather.wind_dir_from_deg)

        # Normalize downwind projection relative to fire centroid.
        proj = (br - centroid_r) * wdr + (bc - centroid_c) * wdc
        proj_span = max(1.0, float(np.max(proj) - np.min(proj)))
        downwind_score = (proj - float(np.min(proj))) / proj_span

        # Boost by wind speed so wind-head matters more on windy days.
        wind_scale = min(1.8, weather.wind_speed_kmh / 14.0)

        # Normalized asset risk proxy: local asset value + proximity to peak asset.
        asset_vals = static.asset_value[burning_rc[:, 0], burning_rc[:, 1]].astype(np.float64)
        max_asset = float(np.max(static.asset_value))
        if max_asset > 0.0:
            peak_r, peak_c = np.unravel_index(int(np.argmax(static.asset_value)), static.shape)
            dist_to_peak = np.hypot(br - peak_r, bc - peak_c)
            asset_score = (asset_vals / max_asset) + 0.5 * np.exp(-dist_to_peak / 12.0)
        else:
            asset_score = np.zeros_like(br)

        base_priority = (
            self.wind_weight * wind_scale * downwind_score
            + self.asset_weight * asset_score
        )

        # Sort faster units (helicopter, engines) first so they claim the highest-risk head.
        ordered_units = sorted(ready_units, key=lambda u: -u.spec.speed_cells_per_step)
        chosen_targets: list[tuple[int, int]] = []
        targets: dict[str, tuple[int, int]] = {}

        for u in ordered_units:
            dists = np.hypot(br - u.row, bc - u.col)
            # Penalize travel steps heavily enough so slow ground units fight nearby
            # active fire instead of thrashing across the map while doing zero actions.
            travel_steps = dists / max(0.5, u.spec.speed_cells_per_step)
            scores = base_priority - self.distance_weight * travel_steps

            # Commitment bonus to reduce target thrashing between steps.
            if u.target is not None:
                prev_dist = np.hypot(br - u.target[0], bc - u.target[1])
                scores = scores + self.stickiness_bonus * (prev_dist <= 2.5)

            # Deconfliction penalty so units spread across the active front.
            if chosen_targets:
                penalty = np.zeros_like(scores)
                for cr, cc in chosen_targets:
                    d_tgt = np.hypot(br - cr, bc - cc)
                    penalty += self.deconflict_penalty * np.exp(
                        -(d_tgt ** 2) / (2.0 * (self.deconflict_radius ** 2))
                    )
                scores = scores - penalty

            idx = int(np.argmax(scores))
            tgt = (int(burning_rc[idx, 0]), int(burning_rc[idx, 1]))
            targets[u.spec.unit_id] = tgt
            chosen_targets.append(tgt)

        return targets
