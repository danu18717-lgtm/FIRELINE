"""Compliance tests: 100m/10min constraints, AI-guided dispatch, and cooldown/capacity."""

from app.config import settings
from app.schemas.contracts import AgentState
from app.services.dispatch_service import MultiAgentDispatchService


def test_spatial_and_temporal_constants():
    assert settings.grid_rows == 64
    assert settings.grid_cols == 64
    assert settings.grid_rows * settings.grid_cols == 4096
    assert settings.cell_size_meters == 100.0
    assert settings.step_duration_minutes == 10
    assert 6 * settings.step_duration_minutes == 60
    assert 144 * settings.step_duration_minutes == 1440


def test_predictive_ai_influences_agent_dispatch_and_deconflicts():
    svc = MultiAgentDispatchService()
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    fire_grid[30][30] = 1

    agents = [
        AgentState(agent_id="U1", agent_type="ground_crew", row=29, col=29, status="available", capacity=1.0),
        AgentState(agent_id="U2", agent_type="ground_crew", row=29, col=30, status="available", capacity=1.0),
        AgentState(agent_id="U3", agent_type="ground_crew", row=28, col=28, status="cooldown", capacity=1.0),
        AgentState(agent_id="U4", agent_type="ground_crew", row=28, col=29, status="available", capacity=0.0),
    ]

    prop_a = [[0.0 for _ in range(64)] for _ in range(64)]
    prop_a[30][31] = 0.95
    prop_a[31][30] = 0.85

    actions_a = svc.select_targets(agents, fire_grid, propagation_map=prop_a, strategy="optimised")
    # Only U1 and U2 are ready (U3 in cooldown, U4 has 0 capacity)
    assert len(actions_a) == 2
    targets_a = {(a.target_row, a.target_col) for a in actions_a}
    assert (30, 31) in targets_a
    assert len(targets_a) == 2  # deconflicted

    # Change predictive AI risk map -> agent target selection changes
    prop_b = [[0.0 for _ in range(64)] for _ in range(64)]
    prop_b[29][31] = 0.99
    actions_b = svc.select_targets(agents, fire_grid, propagation_map=prop_b, strategy="optimised")
    targets_b = {(a.target_row, a.target_col) for a in actions_b}
    assert (29, 31) in targets_b
    assert targets_b != targets_a
