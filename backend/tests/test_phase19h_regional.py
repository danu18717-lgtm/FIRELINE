"""Phase 19H tests: organizer regional threat intelligence, vulnerability, and prioritization."""

from app.services.organizer_regional_intelligence import build_organizer_regional_intelligence
from app.services.organizer_simulation_service import run_organizer_forecast


def test_organizer_regional_intelligence_16_units():
    fg = [[0 for _ in range(64)] for _ in range(64)]
    fg[8][8] = 1  # U1
    elev = [[1500.0 for _ in range(64)] for _ in range(64)]
    fuel = [[0.8 for _ in range(64)] for _ in range(64)]
    moist = [[20.0 for _ in range(64)] for _ in range(64)]
    wu = [[3.0 for _ in range(64)] for _ in range(64)]
    wv = [[0.0 for _ in range(64)] for _ in range(64)]

    fc = run_organizer_forecast(fg, elev, fuel, moist, wu, wv, mode="physics_only", agg_method="noisy_or", n_runs=3, base_seed=42, horizon_steps=6)
    recon = {
        "scenario_id": "CAL01",
        "cutoff_step": 18,
        "units_summary": [
            {"unit_id": f"U{i}", "estimated_burning_cells": 1 if i == 1 else 0, "observed_cells": 200, "observation_coverage": 200 / 256.0}
            for i in range(1, 17)
        ],
    }
    intel = build_organizer_regional_intelligence(recon, fc, fuel, moist)
    assert len(intel["ranked_units"]) == 16
    assert intel["ranked_units"][0]["priority_rank"] == 1
    assert intel["ranked_units"][0]["unit_id"] == "U1"
    assert sum(u["observed_cells"] + u["unknown_cells"] for u in intel["ranked_units"]) == 4096
