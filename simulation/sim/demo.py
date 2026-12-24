"""Runnable demo for the Fireline 64x64 cellular automaton.

Automatically uses `data/static_layers.csv` and `data/weather_scenarios.csv`
if present; otherwise falls back to the built-in synthetic terrain/weather.

Run from the workspace root:
    python -m sim.demo
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_loader import (
    load_static_layers,
    load_weather_scenario,
    make_demo_terrain,
    make_demo_weather,
    make_flat_static,
)
from .runner import run_ensemble, run_simulation
from .types import CellState, SimParams, WeatherStep


def _load_or_fallback(data_dir: Path):
    static_path = data_dir / "static_layers.csv"
    weather_path = data_dir / "weather_scenarios.csv"
    if static_path.exists() and weather_path.exists():
        print(f"Loading CSV datasets from {data_dir} ...")
        static = load_static_layers(static_path)
        weather = load_weather_scenario(weather_path)
        source = "CSV dataset"
    else:
        print("CSV files not found in data/. Using built-in synthetic fallback.")
        static = make_demo_terrain(seed=2026)
        weather = make_demo_weather(scenario="wind_shift", n_steps=100)
        source = "Built-in synthetic fallback (wind_shift)"
    return static, weather, source


def _plot_state_panel(ax, grid: np.ndarray, title: str):
    # Color map: 0=unburned (green), 1=burning (orange-red), 2=burnt (charcoal), 3=non-fuel (blue-grey)
    cmap = matplotlib.colors.ListedColormap(["#2e7d32", "#ff5722", "#37474f", "#78909c"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    params = SimParams()
    flat = make_flat_static(base_moisture=0.15)
    center = [(32, 32)]

    # 1. Sanity scenarios
    calm_res = run_simulation(
        flat,
        [WeatherStep(wind_speed_kmh=0.0)] * 28,
        center,
        seed=42,
        params=params,
    )
    wind_res = run_simulation(
        flat,
        [WeatherStep(wind_speed_kmh=20.0, wind_dir_from_deg=270.0)] * 28,  # from W -> toward E
        center,
        seed=42,
        params=params,
    )

    # 2. Terrain + wind_shift ensemble (50 runs)
    static, weather, source = _load_or_fallback(data_dir)
    ignition = [(32, 24)]
    ens = run_ensemble(static, weather, ignition, n_runs=50, base_seed=2026, params=params)

    print("\n=== Fireline CA Demo Summary ===")
    print(f"Terrain/weather source : {source}")
    print(f"Calm flat burn (28 st) : {calm_res.total_burned_ha:.1f} ha")
    print(f"West wind burn (28 st) : {wind_res.total_burned_ha:.1f} ha")
    print(
        f"Ensemble (n={ens.n_runs})       : "
        f"{ens.burned_area_mean_ha:.1f} ± {ens.burned_area_ci95_half_ha:.1f} ha (95% CI: "
        f"[{ens.burned_area_ci95_low_ha:.1f}, {ens.burned_area_ci95_high_ha:.1f}])"
    )
    print(f"Contained within run   : {ens.contained_fraction * 100:.1f}%")
    if ens.containment_step_mean is not None:
        print(
            f"Mean containment step  : {ens.containment_step_mean:.1f} ± {ens.containment_step_ci95_half:.1f} "
            f"({ens.containment_step_mean * params.step_minutes / 60:.2f} hr)"
        )

    # 3. Diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    _plot_state_panel(
        axes[0, 0], calm_res.final_state.grid, f"Calm Flat (No Wind)\n{calm_res.total_burned_ha:.0f} ha"
    )
    _plot_state_panel(
        axes[0, 1],
        wind_res.final_state.grid,
        f"Wind From West (20 km/h → E)\n{wind_res.total_burned_ha:.0f} ha",
    )

    im = axes[1, 0].imshow(ens.burn_probability_map, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(f"Burn Probability (n={ens.n_runs})\n{source}", fontsize=10)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label="P(burned)")

    t_steps = np.arange(1, len(ens.mean_curve_ha) + 1)
    axes[1, 1].plot(t_steps, ens.mean_curve_ha, color="#d84315", lw=2, label="Mean burned area")
    axes[1, 1].set_title("Ensemble Burned Area Over Time", fontsize=10)
    axes[1, 1].set_xlabel("Step (10 min each)")
    axes[1, 1].set_ylabel("Burned area (ha)")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()

    plt.suptitle("Fireline Mission 01 — CA Simulator Demo", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "sim_demo.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
