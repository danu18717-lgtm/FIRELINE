"""Regional Wildfire Intelligence Engine for 16 geographical units (U1-U16)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


UNIT_SIZE = 16
GRID_UNITS_PER_SIDE = 4
TOTAL_UNITS = 16

# 8-connected neighbor offsets for geographical units (dr, dc, direction_label)
NEIGHBOR_OFFSETS: List[Tuple[int, int, str]] = [
    (-1, 0, "N"),
    (-1, 1, "NE"),
    (0, 1, "E"),
    (1, 1, "SE"),
    (1, 0, "S"),
    (1, -1, "SW"),
    (0, -1, "W"),
    (-1, -1, "NW"),
]


def get_unit_id(row: int, col: int) -> str:
    """Return U1..U16 for a 64x64 cell coordinate."""
    ur = max(0, min(GRID_UNITS_PER_SIDE - 1, row // UNIT_SIZE))
    uc = max(0, min(GRID_UNITS_PER_SIDE - 1, col // UNIT_SIZE))
    return f"U{ur * GRID_UNITS_PER_SIDE + uc + 1}"


def get_unit_bounds(unit_id: str) -> Tuple[int, int, int, int]:
    """Return (row_start, row_end, col_start, col_end) inclusive-exclusive."""
    idx = int(unit_id[1:]) - 1
    ur, uc = divmod(idx, GRID_UNITS_PER_SIDE)
    return ur * UNIT_SIZE, (ur + 1) * UNIT_SIZE, uc * UNIT_SIZE, (uc + 1) * UNIT_SIZE


def get_unit_center(unit_id: str) -> Tuple[float, float]:
    """Return (center_row, center_col) for a unit."""
    r0, r1, c0, c1 = get_unit_bounds(unit_id)
    return (r0 + r1 - 1) / 2.0, (c0 + c1 - 1) / 2.0


def _wind_alignment(wind_deg: float, dir_label: str) -> float:
    """Compute alignment [0.2, 1.5] between wind direction (deg) and spread direction."""
    dir_angles = {
        "N": 0.0,
        "NE": 45.0,
        "E": 90.0,
        "SE": 135.0,
        "S": 180.0,
        "SW": 225.0,
        "W": 270.0,
        "NW": 315.0,
    }
    target_deg = dir_angles.get(dir_label, 0.0)
    diff = math.radians(wind_deg - target_deg)
    return max(0.2, 0.85 + 0.65 * math.cos(diff))


@dataclass
class PredictionRecord:
    prediction_id: str
    prediction_time_min: int
    target_unit: str
    window_start_min: int
    window_end_min: int
    predicted_probability: float
    source_unit: Optional[str]
    under_intervention: bool
    actual_ignition_time_min: Optional[int] = None
    outcome: str = "Pending evaluation"


@dataclass
class RegionalUnitRecord:
    unit_id: str
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    center_row: float
    center_col: float
    status: str = "Unignited"
    suppression_active: bool = False
    ignition_origin: Optional[str] = None
    initial_burning_cell: Optional[Tuple[int, int]] = None
    initial_ignition_time_min: Optional[int] = None
    active_burning_cells: int = 0
    active_fire_area_ha: float = 0.0
    cumulative_burned_area_ha: float = 0.0
    unburned_combustible_area_ha: float = 256.0
    mean_ignition_risk: float = 0.0
    max_ignition_risk: float = 0.0
    propagation_risk: float = 0.0
    projected_additional_burned_area_ha: float = 0.0
    threatened_assets: float = 0.0
    assigned_resources: List[str] = field(default_factory=list)
    operational_priority: float = 0.0
    priority_breakdown: Dict[str, float] = field(default_factory=dict)
    spread_direction: Optional[str] = None
    threatened_neighbors: List[str] = field(default_factory=list)
    was_previously_predicted: bool = False
    potential_source_region: Optional[str] = None
    estimated_arrival_time_min: Optional[int] = None


class RegionalIntelligenceService:
    """Continuously monitors, forecasts, and prioritizes wildfire threats across U1-U16."""

    def __init__(self) -> None:
        self.units: Dict[str, RegionalUnitRecord] = {}
        self.predictions: List[PredictionRecord] = []
        self.events: List[Dict[str, Any]] = []
        self.network_edges: List[Dict[str, Any]] = []
        self.recommendations: List[Dict[str, Any]] = []
        self.forecast_metadata: Dict[str, Any] = {
            "methodology": "Heuristic Fallback",
            "horizon_min": 60,
            "n_runs": 0,
            "execution_time_ms": 0.0,
            "cached": False,
        }
        self._last_step: int = -1
        self._pred_counter: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset all regional intelligence state."""
        self.units = {}
        for i in range(1, TOTAL_UNITS + 1):
            uid = f"U{i}"
            r0, r1, c0, c1 = get_unit_bounds(uid)
            cr, cc = get_unit_center(uid)
            self.units[uid] = RegionalUnitRecord(
                unit_id=uid,
                row_start=r0,
                row_end=r1,
                col_start=c0,
                col_end=c1,
                center_row=cr,
                center_col=cc,
            )
        self.predictions = []
        self.events = []
        self.network_edges = []
        self.recommendations = []
        self._last_step = -1
        self._pred_counter = 0

    def update_from_simulation(
        self,
        fire_grid: List[List[int]],
        step: int,
        elapsed_minutes: int,
        agents: Optional[List[Dict[str, Any]]] = None,
        weather: Optional[Dict[str, Any]] = None,
        ignition_map: Optional[List[List[float]]] = None,
        propagation_map: Optional[List[List[float]]] = None,
        asset_grid: Optional[List[List[float]]] = None,
        strategy: str = "hybrid",
        forecast_horizon_min: int = 60,
        forecast_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Recalculate regional state, network, priorities, recommendations, and prediction evaluations."""
        if step == 0 and self._last_step > 0:
            self.reset()

        agents = agents or []
        weather = weather or {}
        wind_speed = float(weather.get("wind_speed", 12.0))
        wind_dir = float(weather.get("wind_direction", 45.0))
        under_intervention = strategy.lower() != "none"

        prev_statuses = {uid: u.status for uid, u in self.units.items()}

        # 1. Aggregate cell-level metrics per unit
        for uid, rec in self.units.items():
            active = 0
            burned = 0
            unburned = 0
            ign_vals: List[float] = []
            prop_vals: List[float] = []
            assets = 0.0
            assigned: List[str] = []

            for r in range(rec.row_start, rec.row_end):
                row_fire = fire_grid[r]
                for c in range(rec.col_start, rec.col_end):
                    cell_state = row_fire[c]
                    if cell_state == 1:
                        active += 1
                    elif cell_state == 2:
                        burned += 1
                    elif cell_state == 0:
                        unburned += 1

                    if ignition_map is not None:
                        ign_vals.append(float(ignition_map[r][c]))
                    if propagation_map is not None:
                        prop_vals.append(float(propagation_map[r][c]))
                    if asset_grid is not None and cell_state in (0, 1):
                        assets += float(asset_grid[r][c])

            for ag in agents:
                ar = int(round(ag.get("row", -1)))
                ac = int(round(ag.get("col", -1)))
                tr = ag.get("target_row")
                tc = ag.get("target_col")
                in_unit = rec.row_start <= ar < rec.row_end and rec.col_start <= ac < rec.col_end
                targeting_unit = (
                    tr is not None
                    and tc is not None
                    and rec.row_start <= int(tr) < rec.row_end
                    and rec.col_start <= int(tc) < rec.col_end
                )
                if in_unit or targeting_unit:
                    assigned.append(str(ag.get("agent_id", "")))

            rec.active_burning_cells = active
            rec.active_fire_area_ha = float(active)
            rec.cumulative_burned_area_ha = float(active + burned)
            rec.unburned_combustible_area_ha = float(unburned)
            rec.mean_ignition_risk = sum(ign_vals) / len(ign_vals) if ign_vals else 0.0
            rec.max_ignition_risk = max(ign_vals) if ign_vals else 0.0
            rec.propagation_risk = max(prop_vals) if prop_vals else 0.0
            rec.threatened_assets = round(assets, 2)
            rec.assigned_resources = sorted(set(assigned))
            rec.suppression_active = any(
                ag.get("agent_id") in rec.assigned_resources and ag.get("status") in ("suppressing", "moving", "assigned")
                for ag in agents
            )

            if active > 0 and rec.initial_ignition_time_min is None:
                rec.initial_ignition_time_min = elapsed_minutes
                # Find first burning cell in this unit
                for r in range(rec.row_start, rec.row_end):
                    for c in range(rec.col_start, rec.col_end):
                        if fire_grid[r][c] == 1:
                            rec.initial_burning_cell = (r, c)
                            break
                    if rec.initial_burning_cell is not None:
                        break
                if step == 0:
                    rec.ignition_origin = "Dataset-defined initial ignition"
                else:
                    rec.ignition_origin = "Physics-based propagation"
                    # Record missed ignition if no prior prediction existed
                    has_pred = any(
                        p.target_unit == uid and p.prediction_time_min < elapsed_minutes
                        for p in self.predictions
                    )
                    if not has_pred:
                        self._pred_counter += 1
                        self.predictions.append(
                            PredictionRecord(
                                prediction_id=f"P{self._pred_counter:04d}",
                                prediction_time_min=elapsed_minutes,
                                target_unit=uid,
                                window_start_min=elapsed_minutes,
                                window_end_min=elapsed_minutes,
                                predicted_probability=0.0,
                                source_unit=rec.potential_source_region,
                                under_intervention=under_intervention,
                                actual_ignition_time_min=elapsed_minutes,
                                outcome="Missed ignition",
                            )
                        )
                rec.was_previously_predicted = any(
                    p.target_unit == uid and p.prediction_time_min < elapsed_minutes and p.outcome != "Missed ignition"
                    for p in self.predictions
                )

        # 2. Compute Regional Fire Propagation Network (direct & indirect)
        edges: List[Dict[str, Any]] = []
        incoming_risk: Dict[str, Tuple[float, Optional[str], Optional[int]]] = {}

        ignited_units = [u for u in self.units.values() if u.active_burning_cells > 0]
        for src in ignited_units:
            src_idx = int(src.unit_id[1:]) - 1
            sr, sc = divmod(src_idx, GRID_UNITS_PER_SIDE)
            threatened_list: List[str] = []

            for dr, dc, dir_label in NEIGHBOR_OFFSETS:
                nr, nc = sr + dr, sc + dc
                if not (0 <= nr < GRID_UNITS_PER_SIDE and 0 <= nc < GRID_UNITS_PER_SIDE):
                    continue
                tgt_id = f"U{nr * GRID_UNITS_PER_SIDE + nc + 1}"
                tgt = self.units[tgt_id]
                if tgt.active_burning_cells > 0 or tgt.unburned_combustible_area_ha <= 0:
                    continue

                align = _wind_alignment(wind_dir, dir_label)
                wind_factor = min(1.5, 0.5 + wind_speed / 25.0)
                base_spread = max(0.08, min(0.95, (src.active_burning_cells / 25.0) * 0.45 * align * wind_factor))
                if tgt.propagation_risk > 0:
                    base_spread = min(0.98, 0.5 * base_spread + 0.5 * tgt.propagation_risk)

                arrival_min = max(10, int(round(60.0 / max(0.25, align * wind_factor))))
                if arrival_min <= forecast_horizon_min or base_spread >= 0.20:
                    threatened_list.append(tgt_id)
                    edges.append({
                        "source": src.unit_id,
                        "target": tgt_id,
                        "direction": dir_label,
                        "spread_risk": round(base_spread, 3),
                        "estimated_arrival_min": elapsed_minutes + arrival_min,
                        "relative_arrival_min": arrival_min,
                        "is_direct": True,
                    })
                    prev_r = incoming_risk.get(tgt_id, (0.0, None, None))
                    if base_spread > prev_r[0]:
                        incoming_risk[tgt_id] = (base_spread, src.unit_id, elapsed_minutes + arrival_min)

            src.threatened_neighbors = threatened_list
            # Dominant spread direction
            if edges:
                src_edges = [e for e in edges if e["source"] == src.unit_id]
                if src_edges:
                    best_e = max(src_edges, key=lambda x: x["spread_risk"])
                    src.spread_direction = best_e["direction"]

        self.network_edges = edges

        # 3. Automatic Regional State Transitions & Priority Scoring
        uf_map = forecast_result.get("unit_forecasts", {}) if forecast_result else {}
        if forecast_result:
            self.network_edges = forecast_result.get("propagation_network", [])
            self.forecast_metadata = {
                "methodology": forecast_result.get("methodology", "Monte Carlo Physics CA Ensemble"),
                "horizon_min": forecast_result.get("horizon_min", forecast_horizon_min),
                "n_runs": forecast_result.get("n_runs", 0),
                "execution_time_ms": forecast_result.get("execution_time_ms", 0.0),
                "cached": forecast_result.get("cached", False),
            }
        else:
            self.forecast_metadata = {
                "methodology": "Heuristic Fallback (No Physics Ensemble)",
                "horizon_min": forecast_horizon_min,
                "n_runs": 0,
                "execution_time_ms": 0.0,
                "cached": False,
            }

        for uid, rec in self.units.items():
            inc_prob, src_uid, est_arr = incoming_risk.get(uid, (0.0, None, None))
            uf = uf_map.get(uid)
            if uf is not None:
                inc_prob = float(uf.get("ignition_frequency", inc_prob))
                if uf.get("arrival_time_min_median") is not None:
                    est_arr = int(uf["arrival_time_min_median"])

            if rec.active_burning_cells > 0:
                rec.status = "Currently Ignited"
                rec.projected_additional_burned_area_ha = (
                    float(uf["expected_additional_affected_ha"])
                    if uf is not None
                    else round(min(rec.unburned_combustible_area_ha, rec.active_burning_cells * (forecast_horizon_min / 15.0)), 1)
                )
            elif rec.cumulative_burned_area_ha > 0:
                rec.status = "Previously Burned"
                rec.projected_additional_burned_area_ha = 0.0
            else:
                rec.potential_source_region = src_uid
                rec.estimated_arrival_time_min = est_arr
                rec.propagation_risk = inc_prob if uf is not None else max(rec.propagation_risk, inc_prob)
                if inc_prob >= 0.45 or (est_arr is not None and est_arr - elapsed_minutes <= 30):
                    rec.status = "Imminent Spread"
                elif inc_prob >= 0.15:
                    rec.status = "Upcoming Ignition"
                elif rec.max_ignition_risk >= 0.45:
                    rec.status = "Elevated Ignition Risk"
                else:
                    rec.status = "Unignited"
                rec.projected_additional_burned_area_ha = (
                    float(uf["expected_additional_affected_ha"])
                    if uf is not None
                    else round(rec.unburned_combustible_area_ha * inc_prob * 0.25, 1)
                )

            # Priority breakdown (emphasizing preventable future damage)
            proj_score = min(40.0, rec.projected_additional_burned_area_ha * 0.8)
            active_score = min(20.0, rec.active_fire_area_ha * 1.0)
            prop_score = rec.propagation_risk * 20.0
            asset_score = min(15.0, rec.threatened_assets * 0.05)
            urgency_score = 10.0 if rec.status in ("Currently Ignited", "Imminent Spread") else (5.0 if rec.status == "Upcoming Ignition" else 0.0)
            total_priority = round(proj_score + active_score + prop_score + asset_score + urgency_score, 2)
            rec.operational_priority = total_priority
            rec.priority_breakdown = {
                "projected_damage": round(proj_score, 2),
                "active_fire": round(active_score, 2),
                "propagation_risk": round(prop_score, 2),
                "threatened_assets": round(asset_score, 2),
                "urgency": round(urgency_score, 2),
            }

            # Emit state transition events
            old_status = prev_statuses.get(uid, "Unignited")
            if rec.status != old_status:
                if rec.status == "Currently Ignited":
                    self.events.append({
                        "time_min": elapsed_minutes,
                        "type": "critical",
                        "unit": uid,
                        "message": f"{uid} ignition confirmed ({rec.active_burning_cells} active cells)",
                    })
                elif rec.status in ("Upcoming Ignition", "Imminent Spread") and old_status in ("Unignited", "Elevated Ignition Risk"):
                    self.events.append({
                        "time_min": elapsed_minutes,
                        "type": "warning",
                        "unit": uid,
                        "message": f"{uid} identified as {rec.status.lower()} from {src_uid or 'neighbor'}",
                    })
                elif rec.status == "Previously Burned" and old_status == "Currently Ignited":
                    self.events.append({
                        "time_min": elapsed_minutes,
                        "type": "success",
                        "unit": uid,
                        "message": f"Active fire extinguished in {uid}",
                    })

            # Record new predictions for Upcoming / Imminent units
            if rec.status in ("Upcoming Ignition", "Imminent Spread") and step > self._last_step:
                already_pending = any(
                    p.target_unit == uid and p.outcome == "Pending evaluation"
                    for p in self.predictions
                )
                if not already_pending:
                    self._pred_counter += 1
                    self.predictions.append(
                        PredictionRecord(
                            prediction_id=f"P{self._pred_counter:04d}",
                            prediction_time_min=elapsed_minutes,
                            target_unit=uid,
                            window_start_min=elapsed_minutes,
                            window_end_min=elapsed_minutes + forecast_horizon_min,
                            predicted_probability=round(max(inc_prob, rec.propagation_risk), 3),
                            source_unit=src_uid,
                            under_intervention=under_intervention,
                        )
                    )

        # 4. Evaluate previous predictions
        for p in self.predictions:
            if p.outcome != "Pending evaluation":
                continue
            tgt = self.units[p.target_unit]
            if tgt.initial_ignition_time_min is not None:
                p.actual_ignition_time_min = tgt.initial_ignition_time_min
                if p.window_start_min <= tgt.initial_ignition_time_min <= p.window_end_min:
                    p.outcome = "Correct prediction"
                elif tgt.initial_ignition_time_min < p.window_start_min:
                    p.outcome = "Late prediction"
                else:
                    p.outcome = "Early prediction"
            elif elapsed_minutes >= p.window_end_min:
                p.outcome = "False alarm"

        # 5. Generate Recommended Actions
        recs: List[Dict[str, Any]] = []
        ranked = sorted(self.units.values(), key=lambda u: u.operational_priority, reverse=True)
        for u in ranked[:5]:
            if u.operational_priority <= 0:
                continue
            if u.status == "Currently Ignited" and not u.assigned_resources:
                recs.append({
                    "unit": u.unit_id,
                    "priority": u.operational_priority,
                    "action": f"Deploy available firefighting resources to {u.unit_id}",
                    "reason": f"{u.active_burning_cells} active cells, {u.projected_additional_burned_area_ha} ha projected",
                })
            elif u.status in ("Imminent Spread", "Upcoming Ignition"):
                recs.append({
                    "unit": u.unit_id,
                    "priority": u.operational_priority,
                    "action": f"Establish preventive firebreaks near {u.potential_source_region or 'adjacent'}-{u.unit_id} boundary",
                    "reason": f"Spread risk {round(u.propagation_risk * 100)}%, ETA {u.estimated_arrival_time_min}m",
                })
            elif u.threatened_assets > 0 and u.status == "Currently Ignited":
                recs.append({
                    "unit": u.unit_id,
                    "priority": u.operational_priority,
                    "action": f"Protect threatened assets in {u.unit_id} ({len(u.assigned_resources)} units assigned)",
                    "reason": f"Asset exposure {u.threatened_assets}",
                })
        self.recommendations = recs
        self._last_step = step

        return self.get_snapshot()

    def get_prediction_metrics(self) -> Dict[str, Any]:
        """Compute precision, recall, false alarm rate, Brier score, separated by intervention."""
        def _calc(subset: List[PredictionRecord]) -> Dict[str, Any]:
            evaluated = [p for p in subset if p.outcome != "Pending evaluation"]
            if not evaluated:
                return {
                    "total": len(subset),
                    "evaluated": 0,
                    "precision": None,
                    "recall": None,
                    "false_alarm_rate": None,
                    "brier_score": None,
                }
            tp = sum(1 for p in evaluated if p.outcome in ("Correct prediction", "Early prediction", "Late prediction"))
            fp = sum(1 for p in evaluated if p.outcome == "False alarm")
            fn = sum(1 for p in evaluated if p.outcome == "Missed ignition")
            brier = sum((p.predicted_probability - (1.0 if p.actual_ignition_time_min is not None else 0.0)) ** 2 for p in evaluated) / len(evaluated)
            arr_errors = [
                abs(p.actual_ignition_time_min - p.window_start_min)
                for p in evaluated
                if p.actual_ignition_time_min is not None and p.outcome != "Missed ignition"
            ]
            return {
                "total": len(subset),
                "evaluated": len(evaluated),
                "precision": round(tp / (tp + fp), 3) if (tp + fp) > 0 else None,
                "recall": round(tp / (tp + fn), 3) if (tp + fn) > 0 else None,
                "false_alarm_rate": round(fp / len(evaluated), 3),
                "missed_ignition_rate": round(fn / len(evaluated), 3),
                "brier_score": round(brier, 4),
                "mean_arrival_error_min": round(sum(arr_errors) / len(arr_errors), 1) if arr_errors else None,
            }

        return {
            "overall": _calc(self.predictions),
            "no_intervention": _calc([p for p in self.predictions if not p.under_intervention]),
            "under_intervention": _calc([p for p in self.predictions if p.under_intervention]),
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """Return full regional intelligence snapshot for API and frontend."""
        units_list = [
            {
                "unit_id": u.unit_id,
                "row_start": u.row_start,
                "row_end": u.row_end,
                "col_start": u.col_start,
                "col_end": u.col_end,
                "center_row": u.center_row,
                "center_col": u.center_col,
                "status": u.status,
                "suppression_active": u.suppression_active,
                "ignition_origin": u.ignition_origin,
                "initial_burning_cell": list(u.initial_burning_cell) if u.initial_burning_cell else None,
                "initial_ignition_time_min": u.initial_ignition_time_min,
                "active_burning_cells": u.active_burning_cells,
                "active_fire_area_ha": u.active_fire_area_ha,
                "cumulative_burned_area_ha": u.cumulative_burned_area_ha,
                "unburned_combustible_area_ha": u.unburned_combustible_area_ha,
                "mean_ignition_risk": round(u.mean_ignition_risk, 4),
                "max_ignition_risk": round(u.max_ignition_risk, 4),
                "propagation_risk": round(u.propagation_risk, 4),
                "projected_additional_burned_area_ha": u.projected_additional_burned_area_ha,
                "threatened_assets": u.threatened_assets,
                "assigned_resources": u.assigned_resources,
                "operational_priority": u.operational_priority,
                "priority_breakdown": u.priority_breakdown,
                "spread_direction": u.spread_direction,
                "threatened_neighbors": u.threatened_neighbors,
                "was_previously_predicted": u.was_previously_predicted,
                "potential_source_region": u.potential_source_region,
                "estimated_arrival_time_min": u.estimated_arrival_time_min,
            }
            for u in self.units.values()
        ]
        currently_ignited = sorted(
            [u for u in units_list if u["status"] == "Currently Ignited"],
            key=lambda x: x["operational_priority"],
            reverse=True,
        )
        upcoming_ignition = sorted(
            [u for u in units_list if u["status"] in ("Upcoming Ignition", "Imminent Spread", "Elevated Ignition Risk")],
            key=lambda x: x["propagation_risk"],
            reverse=True,
        )
        priority_ranking = sorted(units_list, key=lambda x: x["operational_priority"], reverse=True)

        return {
            "units": units_list,
            "currently_ignited": currently_ignited,
            "upcoming_ignition": upcoming_ignition,
            "priority_ranking": priority_ranking,
            "propagation_network": self.network_edges,
            "recommendations": self.recommendations,
            "predictions": [
                {
                    "prediction_id": p.prediction_id,
                    "prediction_time_min": p.prediction_time_min,
                    "target_unit": p.target_unit,
                    "window_start_min": p.window_start_min,
                    "window_end_min": p.window_end_min,
                    "predicted_probability": p.predicted_probability,
                    "source_unit": p.source_unit,
                    "under_intervention": p.under_intervention,
                    "actual_ignition_time_min": p.actual_ignition_time_min,
                    "outcome": p.outcome,
                }
                for p in self.predictions[-30:]
            ],
            "prediction_metrics": self.get_prediction_metrics(),
            "events": self.events[-30:],
            "forecast_metadata": self.forecast_metadata,
        }
