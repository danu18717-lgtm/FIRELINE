"""Simulation-based Genetic Algorithm (GA) optimiser for dispatch weights.

Optimises the parameter vector of `RiskWeightedPolicy` on a dedicated training
seed set across multiple weather scenarios, keeping the benchmark's evaluation
seeds (2026+) strictly held out to avoid overfitting.

Run from the workspace root:
    python -m agents.optimiser
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from sim import (
    CellState,
    SimParams,
    StaticLayers,
    WeatherStep,
    make_demo_terrain,
    make_demo_weather,
    run_simulation,
)

from .dispatch import RiskWeightedPolicy

# Search bounds for (wind_weight, asset_weight, distance_weight, deconflict_radius,
# deconflict_penalty, stickiness_bonus).
PARAM_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("wind_weight", 0.0, 4.0),
    ("asset_weight", 0.0, 4.0),
    ("distance_weight", 0.1, 3.0),
    ("deconflict_radius", 1.5, 10.0),
    ("deconflict_penalty", 0.0, 3.5),
    ("stickiness_bonus", 0.0, 2.5),
)


@dataclass(frozen=True)
class OptimisedParams:
    """Best dispatch parameter vector found by the GA optimiser."""

    wind_weight: float
    asset_weight: float
    distance_weight: float
    deconflict_radius: float
    deconflict_penalty: float
    stickiness_bonus: float
    train_loss: float
    generations: int
    pop_size: int
    train_scenarios: list[str]
    train_seeds: list[int]

    def to_kwargs(self) -> dict[str, float]:
        return {
            "wind_weight": self.wind_weight,
            "asset_weight": self.asset_weight,
            "distance_weight": self.distance_weight,
            "deconflict_radius": self.deconflict_radius,
            "deconflict_penalty": self.deconflict_penalty,
            "stickiness_bonus": self.stickiness_bonus,
        }


def _clip_gene(vec: np.ndarray) -> np.ndarray:
    out = vec.copy()
    for i, (_, lo, hi) in enumerate(PARAM_BOUNDS):
        out[i] = np.clip(out[i], lo, hi)
    return out


def _random_gene(rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.uniform(lo, hi) for _, lo, hi in PARAM_BOUNDS], dtype=np.float64)


def _evaluate_gene(
    gene: np.ndarray,
    static: StaticLayers,
    scenario_weathers: list[Sequence[WeatherStep]],
    ignition: list[tuple[int, int]],
    train_seeds: Sequence[int],
    params: SimParams,
) -> float:
    """Lower is better: combined burned area + scaled asset loss + small travel cost."""
    kwargs = {name: float(gene[i]) for i, (name, _, _) in enumerate(PARAM_BOUNDS)}
    losses: list[float] = []
    for wseq in scenario_weathers:
        for seed in train_seeds:
            policy = RiskWeightedPolicy(**kwargs)
            res = run_simulation(
                static=static,
                weather_seq=wseq,
                ignition_cells=ignition,
                seed=seed,
                params=params,
                policy=policy,
                stop_when_contained=True,
            )
            affected = (res.final_state.grid == CellState.BURNING) | (
                res.final_state.grid == CellState.BURNT
            )
            asset_loss = float(np.sum(static.asset_value[affected]))
            travel_km = policy.telemetry.total_travel_km
            # Combined objective aligned with Fireline judging metrics.
            loss = res.total_burned_ha + 0.15 * asset_loss + 0.25 * travel_km
            losses.append(loss)
    return float(np.mean(losses))


def optimise_dispatch_ga(
    static: StaticLayers | None = None,
    scenarios: tuple[str, ...] = ("calm", "dry_windy", "wind_shift", "hot_dry_gusty"),
    ignition: list[tuple[int, int]] | None = None,
    train_seeds: Sequence[int] = (1000, 1001, 1002),
    pop_size: int = 12,
    generations: int = 6,
    n_steps: int = 100,
    ga_seed: int = 77,
    save_path: str | Path | None = None,
) -> OptimisedParams:
    """Run an elitist real-coded genetic algorithm to tune RiskWeightedPolicy."""
    rng = np.random.default_rng(ga_seed)
    terrain = static if static is not None else make_demo_terrain(seed=2026)
    ign = ignition if ignition is not None else [(34, 24)]
    params = SimParams(update_moisture=True)
    scenario_weathers = [
        make_demo_weather(scenario=s, n_steps=n_steps, seed=2026) for s in scenarios
    ]

    # Seed population with sensible baseline + random exploration.
    population: list[np.ndarray] = [
        _clip_gene(np.array([1.8, 2.4, 0.65, 4.0, 1.6, 0.9], dtype=np.float64)),
        _clip_gene(np.array([0.8, 1.2, 2.0, 3.0, 1.0, 1.5], dtype=np.float64)),
    ]
    while len(population) < pop_size:
        population.append(_random_gene(rng))

    best_gene = population[0].copy()
    best_loss = float("inf")

    for gen in range(generations):
        scores = np.array(
            [
                _evaluate_gene(g, terrain, scenario_weathers, ign, train_seeds, params)
                for g in population
            ],
            dtype=np.float64,
        )
        order = np.argsort(scores)
        if float(scores[order[0]]) < best_loss:
            best_loss = float(scores[order[0]])
            best_gene = population[order[0]].copy()

        print(
            f"[GA gen {gen + 1}/{generations}] best_loss={best_loss:.1f} | "
            f"gen_mean={float(np.mean(scores)):.1f}"
        )

        if gen == generations - 1:
            break

        # Elitism: keep top 2 individuals unchanged.
        next_pop: list[np.ndarray] = [
            population[order[0]].copy(),
            population[order[1]].copy(),
        ]
        # Tournament selection + blend crossover + Gaussian mutation.
        while len(next_pop) < pop_size:
            c1 = rng.choice(pop_size, size=3, replace=False)
            c2 = rng.choice(pop_size, size=3, replace=False)
            p1 = population[int(c1[np.argmin(scores[c1])])]
            p2 = population[int(c2[np.argmin(scores[c2])])]
            alpha = rng.uniform(0.2, 0.8, size=len(PARAM_BOUNDS))
            child = alpha * p1 + (1.0 - alpha) * p2
            for i, (_, lo, hi) in enumerate(PARAM_BOUNDS):
                if rng.random() < 0.45:
                    child[i] += rng.normal(0.0, 0.14 * (hi - lo))
            next_pop.append(_clip_gene(child))
        population = next_pop

    result = OptimisedParams(
        wind_weight=round(float(best_gene[0]), 4),
        asset_weight=round(float(best_gene[1]), 4),
        distance_weight=round(float(best_gene[2]), 4),
        deconflict_radius=round(float(best_gene[3]), 4),
        deconflict_penalty=round(float(best_gene[4]), 4),
        stickiness_bonus=round(float(best_gene[5]), 4),
        train_loss=round(best_loss, 2),
        generations=generations,
        pop_size=pop_size,
        train_scenarios=list(scenarios),
        train_seeds=list(train_seeds),
    )

    root = Path(__file__).resolve().parent.parent
    out_file = Path(save_path) if save_path is not None else root / "outputs" / "optimised_weights.json"
    out_file.parent.mkdir(exist_ok=True)
    out_file.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print(f"Saved GA-optimised weights to {out_file}")
    return result


def load_optimised_weights(path: str | Path | None = None) -> dict[str, float]:
    """Load saved GA-optimised kwargs for RiskWeightedPolicy."""
    root = Path(__file__).resolve().parent.parent
    target = Path(path) if path is not None else root / "outputs" / "optimised_weights.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    return {name: float(data[name]) for name, _, _ in PARAM_BOUNDS}


if __name__ == "__main__":
    optimise_dispatch_ga()
