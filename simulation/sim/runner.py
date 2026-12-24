"""Single-run and multi-seed ensemble runners with 95% confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .spread import make_initial_state, step
from .types import CellState, SimParams, SimState, StaticLayers, StepInfo, SuppressionAction, WeatherStep

PolicyFn = Callable[[SimState, StaticLayers, WeatherStep, int], Optional[SuppressionAction]]


@dataclass(frozen=True)
class RunResult:
    """Outputs of a single seeded simulation run."""

    seed: int
    final_state: SimState
    history: list[StepInfo]
    total_burned_ha: float
    containment_step: Optional[int]  # first step where burning_cells == 0, or None
    peak_burning_cells: int


@dataclass(frozen=True)
class EnsembleSummary:
    """Aggregate statistics across many seeded runs under identical initial conditions."""

    n_runs: int
    burned_area_mean_ha: float
    burned_area_std_ha: float
    burned_area_ci95_half_ha: float
    burned_area_ci95_low_ha: float
    burned_area_ci95_high_ha: float
    containment_step_mean: Optional[float]
    containment_step_ci95_half: Optional[float]
    contained_fraction: float
    burn_probability_map: np.ndarray  # (H, W) fraction of runs where each cell burned
    burned_area_samples_ha: np.ndarray
    mean_curve_ha: np.ndarray         # (T,) mean burned area at each step


def run_simulation(
    static: StaticLayers,
    weather_seq: Sequence[WeatherStep],
    ignition_cells: list[tuple[int, int]] | np.ndarray,
    seed: int = 0,
    params: SimParams = SimParams(),
    policy: Optional[PolicyFn] = None,
    stop_when_contained: bool = True,
) -> RunResult:
    """Execute one deterministic seeded simulation rollout."""
    rng = np.random.default_rng(seed)
    state = make_initial_state(static, ignition_cells)

    history: list[StepInfo] = []
    containment_step: Optional[int] = None
    peak_burning = int(np.count_nonzero(state.grid == CellState.BURNING))

    for t, w in enumerate(weather_seq):
        actions = policy(state, static, w, t) if policy is not None else None
        state, info = step(state, static, w, rng=rng, params=params, actions=actions)
        history.append(info)
        if info.burning_cells > peak_burning:
            peak_burning = info.burning_cells
        if info.is_contained and containment_step is None:
            containment_step = info.step_idx
            if stop_when_contained:
                break

    final_burned_ha = history[-1].burned_area_ha if history else 0.0
    return RunResult(
        seed=seed,
        final_state=state,
        history=history,
        total_burned_ha=final_burned_ha,
        containment_step=containment_step,
        peak_burning_cells=peak_burning,
    )


def run_ensemble(
    static: StaticLayers,
    weather_seq: Sequence[WeatherStep],
    ignition_cells: list[tuple[int, int]] | np.ndarray,
    n_runs: int = 50,
    base_seed: int = 2026,
    params: SimParams = SimParams(),
    policy: Optional[PolicyFn] = None,
) -> EnsembleSummary:
    """Run `n_runs` independent seeded simulations and report 95% CIs."""
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1")

    t_max = len(weather_seq)
    h, w = static.shape
    burn_counts = np.zeros((h, w), dtype=np.float64)
    burned_samples = np.zeros(n_runs, dtype=np.float64)
    curves = np.zeros((n_runs, t_max), dtype=np.float64)
    containment_steps: list[int] = []

    for i in range(n_runs):
        result = run_simulation(
            static=static,
            weather_seq=weather_seq,
            ignition_cells=ignition_cells,
            seed=base_seed + i,
            params=params,
            policy=policy,
            stop_when_contained=True,
        )
        burned_samples[i] = result.total_burned_ha
        if result.containment_step is not None:
            containment_steps.append(result.containment_step)

        affected = (result.final_state.grid == CellState.BURNING) | (
            result.final_state.grid == CellState.BURNT
        )
        burn_counts += affected.astype(np.float64)

        last_val = result.total_burned_ha
        for t in range(t_max):
            if t < len(result.history):
                curves[i, t] = result.history[t].burned_area_ha
            else:
                curves[i, t] = last_val

    mean_ha = float(np.mean(burned_samples))
    std_ha = float(np.std(burned_samples, ddof=1)) if n_runs > 1 else 0.0
    z95 = 1.96
    ci_half_ha = float(z95 * std_ha / np.sqrt(n_runs)) if n_runs > 1 else 0.0

    if containment_steps:
        cs_arr = np.asarray(containment_steps, dtype=np.float64)
        cs_mean: Optional[float] = float(np.mean(cs_arr))
        cs_std = float(np.std(cs_arr, ddof=1)) if len(cs_arr) > 1 else 0.0
        cs_ci_half: Optional[float] = (
            float(z95 * cs_std / np.sqrt(len(cs_arr))) if len(cs_arr) > 1 else 0.0
        )
    else:
        cs_mean = None
        cs_ci_half = None

    return EnsembleSummary(
        n_runs=n_runs,
        burned_area_mean_ha=mean_ha,
        burned_area_std_ha=std_ha,
        burned_area_ci95_half_ha=ci_half_ha,
        burned_area_ci95_low_ha=mean_ha - ci_half_ha,
        burned_area_ci95_high_ha=mean_ha + ci_half_ha,
        containment_step_mean=cs_mean,
        containment_step_ci95_half=cs_ci_half,
        contained_fraction=len(containment_steps) / n_runs,
        burn_probability_map=burn_counts / n_runs,
        burned_area_samples_ha=burned_samples,
        mean_curve_ha=np.mean(curves, axis=0),
    )
