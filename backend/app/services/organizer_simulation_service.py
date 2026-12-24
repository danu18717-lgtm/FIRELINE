"""Phase 19F: Organizer-Specific Hybrid Physics & Operational ML Wildfire Simulation."""

from __future__ import annotations

from functools import lru_cache
from adaptive_ml.predict_adaptive import AdaptivePropagationPredictor
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from operational_ml.predict_propagation import OperationalPropagationPredictor
from app.services.weather_reconstruction_service import compute_wind_toward_target_ms

NEIGHBORS_8: List[Tuple[int, int, float]] = [
    (-1, 0, 100.0),
    (1, 0, 100.0),
    (0, -1, 100.0),
    (0, 1, 100.0),
    (-1, -1, 141.4214),
    (-1, 1, 141.4214),
    (1, -1, 141.4214),
    (1, 1, 141.4214),
]


@lru_cache(maxsize=4)
def get_predictor(mode):
    if mode == "physics_only":
        return None
    return (
        AdaptivePropagationPredictor()
        if mode == "adaptive_ml"
        else OperationalPropagationPredictor()
    )


def _aggregate_probs(probs: List[float], method: str = "max") -> float:
    if not probs:
        return 0.0
    if method == "noisy_or":
        prod = 1.0
        for p in probs:
            prod *= 1.0 - max(0.0, min(1.0, p))
        return min(1.0, max(0.0, 1.0 - prod))
    return min(1.0, max(0.0, max(probs)))


def step_organizer_fire(
    fire_grid: np.ndarray,
    elevation_grid: np.ndarray,
    fuel_grid: np.ndarray,
    moisture_grid: np.ndarray,
    wind_u_grid: np.ndarray,
    wind_v_grid: np.ndarray,
    rng: np.random.Generator,
    mode: str = "hybrid",
    agg_method: str = "max",
    predictor: Optional[OperationalPropagationPredictor] = None,
    trace=None,
) -> np.ndarray:
    """Advance 64x64 organizer fire_grid by 1 step (10 minutes). States: 0=unburned, 1=burning, 2=burned_out."""
    new_grid = fire_grid.copy()
    burning_cells = list(zip(*np.where(fire_grid == 1)))
    if not burning_cells:
        return new_grid

    # Collect eligible (source -> target) transitions
    candidate_targets: Dict[Tuple[int, int], List[float]] = {}
    batch_rows: List[List[float]] = []
    batch_targets: List[Tuple[int, int]] = []

    contributors = {}
    batch_sources = []
    for sr, sc in burning_cells:
        for dr, dc, dist_m in NEIGHBORS_8:
            tr, tc = sr + dr, sc + dc
            if not (0 <= tr < fire_grid.shape[0] and 0 <= tc < fire_grid.shape[1]):
                continue
            if fire_grid[tr, tc] != 0 or fuel_grid[tr, tc] <= 0.0:
                continue

            slope_deg = math.degrees(
                math.atan2(elevation_grid[tr, tc] - elevation_grid[sr, sc], dist_m)
            )
            wind_proj = compute_wind_toward_target_ms(
                wind_u_grid[sr, sc], wind_v_grid[sr, sc], dr, dc
            )
            fuel = float(fuel_grid[tr, tc])
            moist = float(moisture_grid[tr, tc])

            if mode == "physics_only":
                p = max(
                    0.0,
                    min(
                        0.95,
                        0.25
                        * fuel
                        * max(0.1, 1.0 - (moist if moist <= 1 else moist / 100.0))
                        * (1.0 + 0.05 * wind_proj + 0.02 * slope_deg),
                    ),
                )
                candidate_targets.setdefault((tr, tc), []).append(p)
                if trace is not None:
                    contributors.setdefault((tr, tc), []).append(
                        (p, (sr, sc), (fuel, moist, slope_deg, wind_proj))
                    )
            else:
                batch_rows.append([fuel, moist, slope_deg, wind_proj, dist_m])
                batch_targets.append((tr, tc))
                if trace is not None:
                    batch_sources.append((sr, sc))

    if batch_rows:
        predictor = predictor or get_predictor(mode)
        probs = predictor.model.predict_proba(np.asarray(batch_rows, dtype=float))[:, 1]
        for index, ((tr, tc), p) in enumerate(zip(batch_targets, probs)):
            p_val = float(p)
            if mode == "hybrid":
                # Physical fuel & moisture constraint
                if fuel_grid[tr, tc] <= 0.05 or moisture_grid[tr, tc] >= 80.0:
                    p_val *= 0.2
            candidate_targets.setdefault((tr, tc), []).append(p_val)
            if trace is not None:
                contributors.setdefault((tr, tc), []).append(
                    (p_val, batch_sources[index], batch_rows[index][:4])
                )

    # Stochastic ignition of targets
    for (tr, tc), plist in candidate_targets.items():
        p_agg = _aggregate_probs(plist, method=agg_method)
        if rng.random() < p_agg:
            new_grid[tr, tc] = 1
            if trace is not None:
                # Attribute only realized ignitions. This does not consume simulation RNG.
                _, parent, factors = max(contributors[tr, tc], key=lambda item: item[0])
                trace(parent, (tr, tc), factors)

    # Burnout of previously burning cells
    for sr, sc in burning_cells:
        if rng.random() < 0.35:
            new_grid[sr, sc] = 2

    return new_grid


def run_organizer_forecast(
    initial_fire_grid: List[List[int]],
    elevation_grid: List[List[float]],
    fuel_grid: List[List[float]],
    moisture_grid: List[List[float]],
    wind_u_grid: List[List[float]],
    wind_v_grid: List[List[float]],
    mode: str = "hybrid",
    agg_method: str = "max",
    n_runs: int = 10,
    base_seed: int = 42,
    horizon_steps: int = 6,
    track_spread=False,
    infrastructure=None,
) -> Dict[str, Any]:
    """Run reproducible multi-step ensemble forecast (T+1, T+3, T+6) without mutating inputs."""
    t0 = time.perf_counter()
    fg0 = np.asarray(initial_fire_grid, dtype=int)
    elev = np.asarray(elevation_grid, dtype=float)
    fuel = np.asarray(fuel_grid, dtype=float)
    moist = np.asarray(moisture_grid, dtype=float)
    wu = np.asarray(wind_u_grid, dtype=float)
    wv = np.asarray(wind_v_grid, dtype=float)

    predictor = get_predictor(mode)

    affected_30m = np.zeros((64, 64), dtype=float)
    affected_60m = np.zeros((64, 64), dtype=float)
    area_10m, area_30m, area_60m = [], [], []

    ledger = SpreadLedger(n_runs, infrastructure) if track_spread else None
    for r_idx in range(n_runs):
        if ledger:
            ledger.begin(r_idx)
        rng = np.random.default_rng(base_seed + r_idx)
        fg = fg0.copy()
        for step in range(1, horizon_steps + 1):
            if ledger:
                ledger.minute = step * 10
            fg = step_organizer_fire(
                fg,
                elev,
                fuel,
                moist,
                wu,
                wv,
                rng,
                mode=mode,
                agg_method=agg_method,
                predictor=predictor,
                trace=ledger,
            )
            aff = (fg > 0).astype(float)
            if step == 1:
                area_10m.append(float(aff.sum()))
            if step == 3:
                affected_30m += aff
                area_30m.append(float(aff.sum()))
            if step == 6:
                affected_60m += aff
                area_60m.append(float(aff.sum()))

    affected_30m /= max(1, n_runs)
    affected_60m /= max(1, n_runs)

    # Regional aggregation U1-U16
    units = []
    for i in range(1, 17):
        ur, uc = divmod(i - 1, 4)
        r0, r1 = ur * 16, (ur + 1) * 16
        c0, c1 = uc * 16, (uc + 1) * 16
        init_b = int((fg0[r0:r1, c0:c1] == 1).sum())
        new_30 = float(
            np.maximum(0.0, affected_30m[r0:r1, c0:c1] - (fg0[r0:r1, c0:c1] > 0)).sum()
        )
        new_60 = float(
            np.maximum(0.0, affected_60m[r0:r1, c0:c1] - (fg0[r0:r1, c0:c1] > 0)).sum()
        )
        units.append(
            {
                "unit_id": f"U{i}",
                "estimated_burning_cells": init_b,
                "predicted_new_30m": round(new_30, 2),
                "predicted_new_60m": round(new_60, 2),
            }
        )

    return {
        "spread": ledger.report(fg0) if ledger else None,
        "mode": mode,
        "agg_method": agg_method,
        "n_runs": n_runs,
        "execution_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "expected_affected_10m_ha": round(float(np.mean(area_10m)), 2)
        if area_10m
        else 0.0,
        "expected_affected_30m_ha": round(float(np.mean(area_30m)), 2)
        if area_30m
        else 0.0,
        "expected_affected_60m_ha": round(float(np.mean(area_60m)), 2)
        if area_60m
        else 0.0,
        "units": units,
    }


class SpreadLedger:
    """Attribute each simulated new cell once to its strongest parent's initial region."""

    def __init__(self, runs, infrastructure):
        self.infrastructure = infrastructure
        self.runs = runs
        self.events = []
        self.zone = np.arange(64)[:, None] // 16 * 4 + np.arange(64)[None, :] // 16 + 1

    def begin(self, run):
        self.run = run
        self.paths = {}

    def __call__(self, parent, child, factors):
        path = self.paths.get(parent, (int(self.zone[parent]),))
        target = int(self.zone[child])
        if path[-1] != target:
            path += (target,)
        self.paths[child] = path
        origin = path[0]
        self.events.append(
            (
                self.minute,
                self.run,
                origin,
                int(self.zone[child]),
                parent,
                child,
                factors,
                path,
            )
        )

    def report(self, fire):
        from collections import defaultdict

        active = [f"U{i}" for i in np.unique(self.zone[fire == 1])]
        horizons = {}
        for horizon in (10, 30, 60):
            reach = np.zeros((64,64), dtype=int)
            groups = defaultdict(list)
            for event in self.events:
                minute, run, origin, target, parent, child, factors, path = event
                if minute > horizon:
                    continue
                reach[child] += 1
                groups[0, target].append(event)
                if origin != target:
                    groups[origin, target].append(event)
            edges = []
            units = {}
            for (origin, target), events in groups.items():
                means = {}
                for name, values in zip(
                    ("fuel", "moisture", "slope", "wind"), zip(*(e[6] for e in events))
                ):
                    valid = [v for v in values if math.isfinite(v)]
                    if valid:
                        means[name] = round(sum(valid) / len(valid), 3)
                first = min(events, key=lambda e: e[0])
                item = dict(
                    target=f"U{target}",
                    hits=len({e[1] for e in events}),
                    expected=round(len(events) / self.runs, 2),
                    first_min=first[0],
                    factors=means,
                )
                if not origin:
                    item["first_cell"] = list(map(int, first[5]))
                    if self.infrastructure is not None:
                        item["exposed"] = round(
                            sum(int(self.infrastructure[e[5]]) for e in events)
                            / self.runs,
                            2,
                        )
                if origin:
                    item.update(
                        source=f"U{origin}",
                        paths=[[f"U{z}" for z in route]
                               for route in sorted({e[7] for e in events})],
                        witness=[list(map(int, cell)) for cell in first[4:6]],
                    )
                    edges.append(item)
                else:
                    units[item["target"]] = item
            edges.sort(key=lambda e: -e["expected"])
            incoming, outgoing = defaultdict(list), defaultdict(list)
            for edge in edges:
                incoming[edge["target"]].append(edge["source"])
                outgoing[edge["source"]].append(edge["target"])
            horizons[str(horizon)] = dict(
                reach=reach.tolist(), edges=edges, units=units, incoming=dict(incoming), outgoing=dict(outgoing),
                upcoming=[uid for uid in incoming if uid not in active],
            )
        return dict(runs=self.runs, horizons=horizons, active=active,
                    independent_ignition_supported=False)
