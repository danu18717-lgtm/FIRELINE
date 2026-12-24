# Why these methods fit the task

[Implementation and evidence](ARCHITECTURE_TRACEABILITY.md) · [Research citations](RESEARCH_PAPERS.md)

## Observation before prediction

A late packet can describe the past while still being unavailable at decision time. Both event and availability steps must pass the checkpoint. Command preparation uses the latest normalized thermal value in a six-step window with threshold 0.5. Quality weighting and age decay are separate reconstruction options. This makes the decision reproducible but can discard conflicting observations. A blank observation history provides no basis for asserting a fire-free forest.

Meteorological bearings describe where wind comes from. Converting them to components before inverse-square interpolation avoids averaging 359° and 1° into a southerly wind. The distance floor bounds station influence. Projection onto each source–target direction distinguishes downwind from upwind transitions. Replay advances with available observations. Forecasts holding current weather cannot anticipate a wind shift.

## From a cell to a regional decision

Repeated ten-minute stochastic transitions allow a changing fire perimeter. The physics option scales local spread with fuel, moisture, projected wind and slope. It is a heuristic informed by fire behaviour. No complete Rothermel energy balance is implemented. Noisy-OR combines candidate probabilities as one minus the product of their complements. Correlated neighbours can exaggerate exposure. The maximum alternative can ignore cumulative pressure.

The operational classifier scores individual source–target pairs. The adaptive model can accept partial feature vectors. Historical segmentation instead uses previous fire masks and normalized environmental fields over a much larger physical area. Resizing those outputs would not recover ten-minute dynamics. Independent ignition susceptibility requires separate inputs and never injects events into forecasts.

The dashboard uses sixteen 16 × 16-cell units. This keeps crew decisions legible while hiding within-unit gradients. Terrain geometry and canopy respond to dataset layers. Visual density and elevation exaggeration are display choices. Unit counts come from grid states. Burning, burned-out and extinguished cells have different meanings.

The spread ledger follows each simulated child through its strongest parent to its initial unit. This avoids double counting but suppresses competing explanations. Upcoming units summarize simulated arrivals. Run counts are neither observed causation nor calibrated ignition probabilities.

## Dispatch and feedback

Active cells receive 2.5 points each and expected 30-minute growth receives 1.8 per cell. Longer growth, vulnerability, infrastructure exposure, outward spread and reachable intervention opportunities also contribute. These design weights can favor large current incidents. Missing evidence can lower a score.

A* serves a separate route planner. Command dispatch runs Dijkstra on traversable grid edges for eligible crews, excluding water and transit through active fire. Nearest and priority make greedy choices. Joint assignment balances competing crews and distinct destinations through [SciPy linear assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html). Frontline combines 55% local exposure and 45% regional priority with travel discounting. Capacity, speed and cooldown restrict the feasible set.

Replanning responds to changing fires and depleted crews. It can reverse previous choices and has no guarantee of minimizing final area. The [paired comparison](../backend/app/services/command_benchmark.py) starts each strategy from a common checkpoint. Diverging states may consume random draws differently. Compare area, time, travel and capacity together.
