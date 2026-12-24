"""Phase 19H: Organizer Regional Threat Intelligence, Vulnerability Assessment & Dynamic Prioritization."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

DEFAULT_WEIGHTS = {
    "current_fire": 2.5,
    "spread_30m": 1.8,
    "spread_60m": 1.0,
    "vulnerability": 10.0,
}


def compute_regional_vulnerability(
    fuel_grid: List[List[float]],
    moisture_grid: List[List[float]],
) -> List[Dict[str, Any]]:
    """Compute intrinsic environmental vulnerability for U1-U16 from organizer terrain."""
    fuel = np.asarray(fuel_grid, dtype=float)
    moist = np.asarray(moisture_grid, dtype=float)
    vulns: List[Dict[str, Any]] = []
    for i in range(1, 17):
        ur, uc = divmod(i - 1, 4)
        r0, r1 = ur * 16, (ur + 1) * 16
        c0, c1 = uc * 16, (uc + 1) * 16
        f_sub = fuel[r0:r1, c0:c1]
        m_sub = moist[r0:r1, c0:c1]
        burnable = int((f_sub > 0).sum())
        mean_fuel = float(f_sub.mean())
        mean_moist = float(m_sub.mean())
        # Intrinsic heuristic vulnerability in [0, 1]
        v_score = None
        if np.isfinite(mean_fuel) and np.isfinite(mean_moist):
            v_score = round(
                max(
                    0.0,
                    min(
                        1.0, mean_fuel * (1.0 - mean_moist / 100.0) * (burnable / 256.0)
                    ),
                ),
                4,
            )
        vulns.append(
            {
                "unit_id": f"U{i}",
                "burnable_cells": burnable,
                "mean_fuel_density": round(mean_fuel, 4),
                "mean_moisture": round(mean_moist, 2),
                "vulnerability_score": v_score,
            }
        )
    return vulns


def _threat_category(score: float, coverage: float) -> str:
    if coverage < 0.05 and score < 5.0:
        return "Insufficient evidence"
    if score >= 25.0:
        return "Critical"
    if score >= 12.0:
        return "High"
    if score >= 4.0:
        return "Moderate"
    return "Low"


def build_organizer_regional_intelligence(
    recon: Dict[str, Any],
    forecast: Dict[str, Any],
    fuel_grid: List[List[float]],
    moisture_grid: List[List[float]],
    weights: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Combine causal reconstruction, Phase 19G forecast, and terrain vulnerability for U1-U16."""
    w = weights or DEFAULT_WEIGHTS
    vulns = {
        v["unit_id"]: v
        for v in compute_regional_vulnerability(fuel_grid, moisture_grid)
    }
    fc_units = {u["unit_id"]: u for u in forecast["units"]}
    rc_units = {u["unit_id"]: u for u in recon["units_summary"]}

    ranked: List[Dict[str, Any]] = []
    for i in range(1, 17):
        uid = f"U{i}"
        rc = rc_units[uid]
        fc = fc_units[uid]
        vl = vulns[uid]
        ur, uc = divmod(i - 1, 4)
        center_r, center_c = ur * 16 + 8, uc * 16 + 8

        cur_b = rc["estimated_burning_cells"]
        s30 = fc["predicted_new_30m"]
        s60 = fc["predicted_new_60m"]
        v_score = vl["vulnerability_score"]
        cov = rc["observation_coverage"]

        threat_score = round(
            w["current_fire"] * cur_b
            + w["spread_30m"] * s30
            + w["spread_60m"] * s60
            + w["vulnerability"] * (v_score or 0.0),
            2,
        )
        ranked.append(
            {
                "unit_id": uid,
                "estimated_burning_cells": cur_b,
                "observed_cells": rc["observed_cells"],
                "unknown_cells": 256 - rc["observed_cells"],
                "observation_coverage": cov,
                "predicted_new_30m": s30,
                "predicted_new_60m": s60,
                "vulnerability_score": v_score,
                "threat_score": threat_score,
                "threat_category": _threat_category(threat_score, cov),
                "target_cell": [center_r, center_c],
            }
        )

    ranked.sort(key=lambda x: x["threat_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["priority_rank"] = idx

    return {
        "scenario_id": recon["scenario_id"],
        "cutoff_step": recon["cutoff_step"],
        "forecast_mode": forecast["mode"],
        "agg_method": forecast["agg_method"],
        "weights": w,
        "ranked_units": ranked,
    }


def rank_command_regions(units, spread, fire, previous, resources, routes):
    """Score action priorities in points, keeping simulated outcomes separate from observations."""
    from .regional_intelligence_service import get_unit_bounds

    forecast = spread["horizons"]["60"]
    for unit in units:
        uid = unit["unit_id"]
        r0, r1, c0, c1 = get_unit_bounds(uid)
        zone = fire[r0:r1, c0:c1]
        active = int((zone == 1).sum())
        future = forecast["units"].get(uid, {})
        growth = future.get("expected", 0)
        outbound = sum(
            edge["expected"] for edge in forecast["edges"] if edge["source"] == uid
        )
        exposure = future.get("exposed")
        target = future.get("first_cell")
        times = []
        for crew in resources:
            if crew.unit_id not in routes:
                continue
            dist = routes[crew.unit_id][0].reshape(64, 64)
            if active:
                d = dist[r0:r1, c0:c1][zone == 1].min()
            elif target:
                d = dist[tuple(target)]
            else:
                continue
            if np.isfinite(d):
                times.append(float(d) / crew.speed_cells_per_step)
        eta = min(times, default=None)
        # Accessible growth is an opportunity proxy, not an estimate of fire prevented.
        opportunity = min(20, growth + outbound) / (1 + eta) if eta is not None else 0
        factors = {
            "active fire": 2.5 * active,
            "30 min spread": 1.8 * unit["predicted_new_30m"],
            "60 min area": growth,
            "vulnerability": 10 * (unit["vulnerability_score"] or 0),
            "outgoing spread": 1.5 * outbound,
            "infrastructure": 5 * (exposure or 0),
            "accessible intervention": opportunity,
        }
        score = round(sum(factors.values()), 2)
        category = (
            "Critical"
            if score >= 250
            else "High"
            if score >= 80
            else "Moderate"
            if score >= 15
            else "Low"
        )
        reasons = [
            k for k, v in sorted(factors.items(), key=lambda pair: -pair[1]) if v > 0
        ][:3]
        delta = (
            None
            if previous is None
            else active - int((previous[r0:r1, c0:c1] == 1).sum())
        )
        unit.update(
            threat_score=score,
            threat_category=category,
            reason=", ".join(reasons) or "No current exposure",
            intervention="Suppress active fire"
            if active
            else "Stage near forecast entry"
            if growth
            else "Monitor",
            new_ignitions=None
            if previous is None
            else int(((zone == 1) & (previous[r0:r1, c0:c1] == 0)).sum()),
            active_delta=delta,
            severity="Severe"
            if active >= 26
            else "Elevated"
            if active >= 6
            else "Limited"
            if active
            else "Inactive",
            outgoing_cells=round(outbound, 2),
            exposed_cells=exposure,
            access_min=int(np.ceil(eta) * 10) if eta is not None else None,
            opportunity=round(opportunity, 2),
            score_parts={k: round(v, 3) for k, v in factors.items()},
        )
    units.sort(key=lambda u: (-u["threat_score"], int(u["unit_id"][1:])))
    for i, unit in enumerate(units, 1):
        unit["priority_rank"] = i
