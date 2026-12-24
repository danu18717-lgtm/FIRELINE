"""Autonomous multi-agent dispatch: Baseline (reactive) vs Optimised (AI-guided)."""

import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from app.schemas.contracts import AgentState, ContainmentAction


class MultiAgentDispatchService:
    """Computes coordinated containment actions for firefighting agents."""

    def select_targets(
        self,
        agents: List[AgentState],
        fire_grid: List[List[int]],
        propagation_map: Optional[List[List[float]]] = None,
        vulnerability_map: Optional[List[List[float]]] = None,
        strategy: str = "optimised",
        asset_weight: float = 1.2805,
        distance_weight: float = 1.8006,
        deconflict_penalty: float = 1.7436,
    ) -> List[ContainmentAction]:
        """Select containment targets for ready agents.

        - 'baseline': reactive nearest-burning-cell dispatch (no ML risk maps).
        - 'optimised': AI-guided prioritisation using propagation_map + vulnerability_map
          with coordinated deconfliction.
        """
        fire_arr = np.asarray(fire_grid, dtype=int)
        burning_coords = list(zip(*np.where(fire_arr == 1)))
        if not burning_coords:
            return []

        prop_arr = np.asarray(propagation_map, dtype=float) if propagation_map is not None else None
        vuln_arr = np.asarray(vulnerability_map, dtype=float) if vulnerability_map is not None else None

        assigned: Set[Tuple[int, int]] = set()
        actions: List[ContainmentAction] = []

        for agent in agents:
            if agent.status not in ("available", "idle", "active") or agent.capacity <= 0:
                continue

            best_target: Optional[Tuple[int, int]] = None
            best_score = -float("inf")

            if strategy == "baseline" or prop_arr is None:
                # Reactive nearest-fire dispatch
                best_dist = float("inf")
                for r, c in burning_coords:
                    d = math.hypot(r - agent.row, c - agent.col)
                    if d < best_dist:
                        best_dist = d
                        best_target = (r, c)
            else:
                # Optimised: AI-guided target prioritisation
                # Consider burning cells and eligible high-risk neighbors
                candidates = set(burning_coords)
                high_risk = np.argwhere(prop_arr > 0.0)
                for r, c in high_risk:
                    candidates.add((int(r), int(c)))

                for r, c in candidates:
                    d = math.hypot(r - agent.row, c - agent.col)
                    p_val = float(prop_arr[r, c])
                    v_val = float(vuln_arr[r, c]) if vuln_arr is not None else 0.0
                    deconf = deconflict_penalty if (r, c) in assigned else 0.0
                    score = (p_val * 10.0) + (asset_weight * v_val) - (distance_weight * d * 0.05) - deconf
                    if score > best_score:
                        best_score = score
                        best_target = (r, c)

            if best_target is not None:
                assigned.add(best_target)
                actions.append(
                    ContainmentAction(
                        action_type="extinguish" if fire_arr[best_target] == 1 else "firebreak",
                        target_row=best_target[0],
                        target_col=best_target[1],
                        radius_cells=1,
                        agent_id=agent.agent_id,
                    )
                )

        return actions


    def select_targets_hybrid(
        self,
        agents: List[AgentState],
        fire_grid: List[List[int]],
        propagation_map: Optional[List[List[float]]] = None,
        vulnerability_map: Optional[List[List[float]]] = None,
        asset_weight: float = 1.2805,
        distance_weight: float = 1.8006,
        deconflict_penalty: float = 1.7436,
    ) -> List[ContainmentAction]:
        """Hybrid adaptive dispatch: prioritise active-fire suppression, then predictive firebreaks."""
        fire_arr = np.asarray(fire_grid, dtype=int)
        burning_coords = list(zip(*np.where(fire_arr == 1)))
        if not burning_coords:
            return []

        prop_arr = np.asarray(propagation_map, dtype=float) if propagation_map is not None else None
        vuln_arr = np.asarray(vulnerability_map, dtype=float) if vulnerability_map is not None else None

        assigned_counts: Dict[Tuple[int, int], int] = {}
        assigned_preventive: Set[Tuple[int, int]] = set()
        actions: List[ContainmentAction] = []

        # Estimate suppression demand per burning cell (1-2 agents based on local spread threat)
        burning_demand: Dict[Tuple[int, int], int] = {}
        for r, c in burning_coords:
            r0, r1 = max(0, r - 1), min(fire_arr.shape[0], r + 2)
            c0, c1 = max(0, c - 1), min(fire_arr.shape[1], c + 2)
            local_prop = float(prop_arr[r0:r1, c0:c1].max()) if prop_arr is not None else 0.0
            burning_demand[(r, c)] = 2 if local_prop > 0.02 or len(burning_coords) == 1 else 1

        preventive_candidates: List[Tuple[int, int]] = []
        if prop_arr is not None:
            for r, c in np.argwhere(prop_arr > 0.0):
                pt = (int(r), int(c))
                if fire_arr[pt] == 0:
                    preventive_candidates.append(pt)

        for agent in agents:
            if agent.status not in ("available", "idle", "active") or agent.capacity <= 0:
                continue

            # Baseline-enhanced Hybrid: preserve nearest-burning-cell suppression,
            # using ML propagation + vulnerability to break ties among similarly reachable fronts.
            best_target: Optional[Tuple[int, int]] = None
            action_type = "extinguish"
            min_dist = min(math.hypot(r - agent.row, c - agent.col) for r, c in burning_coords)
            near_burning = [
                (r, c)
                for r, c in burning_coords
                if math.hypot(r - agent.row, c - agent.col) <= min_dist + 1.5
            ]

            # Check if any near-burning cell still needs suppression (below burning_demand)
            unmet_burning = [
                (r, c)
                for r, c in near_burning
                if assigned_counts.get((r, c), 0) < burning_demand.get((r, c), 1)
            ]
            best_score = -float("inf")
            if unmet_burning:
                for r, c in unmet_burning:
                    d = math.hypot(r - agent.row, c - agent.col)
                    r0, r1 = max(0, r - 1), min(fire_arr.shape[0], r + 2)
                    c0, c1 = max(0, c - 1), min(fire_arr.shape[1], c + 2)
                    local_prop = float(prop_arr[r0:r1, c0:c1].max()) if prop_arr is not None else 0.0
                    local_vuln = float(vuln_arr[r0:r1, c0:c1].max()) if vuln_arr is not None else 0.0
                    deconf = 0.25 * assigned_counts.get((r, c), 0)
                    score = (local_prop * 10.0) + (asset_weight * local_vuln) - d - deconf
                    if score > best_score:
                        best_score = score
                        best_target = (r, c)
            elif preventive_candidates:
                action_type = "firebreak"
                for r, c in preventive_candidates:
                    if (r, c) in assigned_preventive:
                        continue
                    d = math.hypot(r - agent.row, c - agent.col)
                    p_val = float(prop_arr[r, c]) if prop_arr is not None else 0.0
                    v_val = float(vuln_arr[r, c]) if vuln_arr is not None else 0.0
                    score = (p_val * 10.0) + (asset_weight * v_val) - (distance_weight * 0.2 * d)
                    if score > best_score:
                        best_score = score
                        best_target = (r, c)
                if best_target is not None:
                    assigned_preventive.add(best_target)

            if best_target is not None:
                assigned_counts[best_target] = assigned_counts.get(best_target, 0) + 1
                actions.append(
                    ContainmentAction(
                        action_type=action_type,
                        target_row=best_target[0],
                        target_col=best_target[1],
                        radius_cells=1,
                        agent_id=agent.agent_id,
                    )
                )

        return actions

    def select_targets_regional_priority(
        self,
        agents: List[AgentState],
        fire_grid: List[List[int]],
        regional_units: Optional[List[Dict[str, Any]]] = None,
        propagation_map: Optional[List[List[float]]] = None,
    ) -> List[ContainmentAction]:
        """Experimental regional-priority dispatch: balances active suppression and upcoming-unit prevention."""
        fire_arr = np.asarray(fire_grid, dtype=int)
        burning_coords = list(zip(*np.where(fire_arr == 1)))
        if not burning_coords:
            return []

        unit_prio = {u["unit_id"]: float(u.get("operational_priority", 0.0)) for u in (regional_units or [])}
        unit_assigned: Dict[str, int] = {}
        assigned_targets: Set[Tuple[int, int]] = set()
        actions: List[ContainmentAction] = []

        for agent in agents:
            if agent.status not in ("available", "idle", "active") or agent.capacity <= 0:
                continue

            best_target: Optional[Tuple[int, int]] = None
            best_score = -float("inf")
            for r, c in burning_coords:
                if (r, c) in assigned_targets and len(burning_coords) > len(assigned_targets):
                    continue
                uid = f"U{(r // 16) * 4 + (c // 16) + 1}"
                prio = unit_prio.get(uid, 10.0)
                marginal = prio / (1.0 + 0.6 * unit_assigned.get(uid, 0))
                d = math.hypot(r - agent.row, c - agent.col)
                score = marginal - 1.2 * d
                if score > best_score:
                    best_score = score
                    best_target = (r, c)

            if best_target is not None:
                uid = f"U{(best_target[0] // 16) * 4 + (best_target[1] // 16) + 1}"
                unit_assigned[uid] = unit_assigned.get(uid, 0) + 1
                assigned_targets.add(best_target)
                actions.append(
                    ContainmentAction(
                        action_type="extinguish",
                        target_row=best_target[0],
                        target_col=best_target[1],
                        radius_cells=1,
                        agent_id=agent.agent_id,
                    )
                )

        return actions
