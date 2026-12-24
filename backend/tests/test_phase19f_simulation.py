"""Phase 19F tests: organizer-specific hybrid physics & operational ML simulation."""

from app.services.organizer_simulation_service import _aggregate_probs, run_organizer_forecast


def test_aggregation_bounds():
    assert _aggregate_probs([0.4, 0.7], "max") == 0.7
    noisy = _aggregate_probs([0.5, 0.5], "noisy_or")
    assert abs(noisy - 0.75) < 1e-6
    assert 0.0 <= _aggregate_probs([0.9, 0.9, 0.9], "noisy_or") <= 1.0


def test_organizer_forecast_modes_and_reproducibility():
    fg = [[0 for _ in range(64)] for _ in range(64)]
    fg[32][32] = 1
    elev = [[1500.0 for _ in range(64)] for _ in range(64)]
    fuel = [[0.8 for _ in range(64)] for _ in range(64)]
    fuel[32][33] = 0.0  # non-burnable barrier
    moist = [[20.0 for _ in range(64)] for _ in range(64)]
    wu = [[3.0 for _ in range(64)] for _ in range(64)]
    wv = [[0.0 for _ in range(64)] for _ in range(64)]

    for mode in ("physics_only", "ml_guided", "hybrid"):
        r1 = run_organizer_forecast(fg, elev, fuel, moist, wu, wv, mode=mode, n_runs=3, base_seed=42, horizon_steps=6)
        r2 = run_organizer_forecast(fg, elev, fuel, moist, wu, wv, mode=mode, n_runs=3, base_seed=42, horizon_steps=6)
        assert r1["expected_affected_60m_ha"] == r2["expected_affected_60m_ha"]
        assert r1["expected_affected_60m_ha"] >= r1["expected_affected_30m_ha"] >= r1["expected_affected_10m_ha"]
        assert len(r1["units"]) == 16
