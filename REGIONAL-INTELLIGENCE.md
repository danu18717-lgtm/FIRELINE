# FIRELINE regional intelligence and resource optimization

23 December 2026 · Command overview · Pre-change Git checkpoint `8bc9195`

The command overview now uses one versioned backend session for fire, forecasts, priorities, movement and assignments. The five sections share the same state. No model was retrained. The separate synthetic analysis workspace and the existing Terrain3D camera controls remain in place.

## How to read the panel

**Currently Ignited Units** counts grid cells in state 1 within each 16 × 16 region. Each simulation cell is one hectare. Thermal reconstruction is a checkpoint estimate, explicit input fire is labelled dataset state, and subsequent states are simulation estimates. Observation coverage remains tied to the checkpoint. The trend is the change in active cells over ten minutes, alongside newly ignited cells and cumulative suppression in that region. Limited means 1–5 burning cells, elevated means 6–25, and severe means 26 or more. These are display thresholds.

**Upcoming Ignition Units** includes only non-burning regions reached in the selected forecast window. **Fire Propagation Network** also includes spread into already burning regions. The selected engine runs three seeded six-step simulations without future suppression, using checkpoint weather. For each realized ignition the engine retains the strongest contributing adjacent source under the selected model, then follows its lineage to a currently burning origin. This is a reproducible attribution rule for combined exposures. Other neighbors can also contribute. Links represent origin-to-destination spread, including multi-step paths. The ledger stores the sequence of regions visited by each parent chain, collapsing consecutive repeats. An origin crossing directly into a target counts as direct even when the fire has already moved several cells within its source. A chain crossing another region first is indirect. Both paths can exist for one pair. Each edge displays a sample entry transition. Each horizon exposes incoming and outgoing indices, active origins and a unique upcoming list built from incoming destinations minus currently burning regions. Within each run a cell can transition from unburned to burning only once. Target totals are aggregated from those events before rounding, independently of how many sources arrive. Arrows join regional centers.

The 10, 30 and 60 minute views count cumulative new cells divided by three and the number of runs with at least one arrival. Three runs provide a coarse scenario signal. They do not establish calibrated probabilities, cause, or forecast accuracy. Environmental values summarize contributing transitions. Wind is the signed projection toward the target, slope comes from the elevation difference, and fuel and moisture use normalized target measurements where available. Independent ignition outside the active front is not predicted by this engine.

**Priority Ranking** sorts all 16 regions by descending points, with numeric zone ID breaking ties. A non-burning region can outrank an active one. The score includes the following terms.

| Evidence | Points |
|---|---|
| Current fire | 2.5 per active cell |
| Expected growth | 1.8 per new cell at 30 min plus 1 per new cell at 60 min |
| Vulnerability | 10 × existing fuel and moisture vulnerability, when supported |
| Neighbor threat | 1.5 per expected new cell attributed to this origin outside the region at 60 min |
| Infrastructure | 5 per expected new cell within one grid cell of a mapped settlement or critical site |
| Intervention opportunity | Smaller of 20 and expected local plus outgoing growth, divided by 1 plus shortest travel time in ten-minute steps. Requires a reachable active cell or projected entry cell and an eligible crew. |

Critical starts at 250, High at 80 and Moderate at 15. Other scores are Low. The three largest positive terms explain the ranking. The horizon control changes the reach display. Ranking always blends 30 and 60 minutes to keep dispatch decisions independent of the viewer’s filter. The weights, categories and intervention opportunity are decision heuristics. Opportunity is not a measured reduction in burned area. Unsupported evidence contributes no points. General asset values alone are not treated as critical infrastructure.

**Resource Optimization** prefixes firefighting identifiers with R to distinguish them from U1–U16 regions. Eligible crews need positive speed, at least one remaining cell of capacity and no cooldown. Eight-neighbor shortest paths avoid mapped water, transit through burning cells and blocked diagonal corners. Movement spends the speed budget on cardinal and diagonal distances. ETA is rounded up to ten-minute intervals. Every step executes the displayed plan, applies suppression and spread, and reassesses the resulting grid. A strategy change recalculates assignments without advancing time.

- Nearest remains the default. It had the lowest mean final affected area in the existing [historical benchmark](backend/containment_evaluation/leaderboard_phase20a1_fresh.json). That benchmark predates this revision.
- Priority favors the highest regional threat after travel cost. Optimized uses a joint minimum-cost matching of crews to distinct reachable burning cells, with travel time offset by four times normalized priority times one plus the remaining capacity fraction.
- No Dispatch clears actual assignments and shows the joint plan as advice only. Preventive staging is advisory. Actual suppression targets burning cells. No new strategy superiority is claimed.


## Runtime verification

The main command workspace uses the existing organizer simulation and containment services. The separate analysis workspace and its legacy regional adapter were inspected and retained. No training or model replacement was performed.

| Component | Result | Evidence |
|---|---|---|
| Current fire and provenance | PASS | CAL01 checkpoint 30 has 143 active cells across all 16 regions. Regional sums and individual bounds agree with the grid. Burned-out state 2 was excluded in the fixture. |
| Upcoming ignition and network | PASS | At 10, 30 and 60 minutes CAL01 has 19, 30 and 41 links and zero non-burning targets. All 16 units are already active. The synthetic training dataset selected explicitly in the browser produced three upcoming regions. |
| Multi-source synchronization | PASS | A controlled CSV with opposing U2 and U4 fronts generated one U3 target with both sources. U2 listed U3, the U2 → U3 edge was selected, then U3 became active after one step and left Upcoming. A separate cell-ledger test covers U2 → U6 → U7. |
| Ranking and resource planning | PASS | All 16 units ranked. Tests switched priority, blocked access, exhausted capacity and applied cooldown. No Dispatch left crews stationary without suppression. Nearest remains recommended on historical mean final affected area of 2,191.90 ha versus 2,216.17 ha for improved optimized. |
| Forest integration | PASS | Chromium selected U7 → U3 and U2 → U3 and verified source and target bindings. Cyan and amber mark source and target terrain. Link selection uses the existing overview preset. Individual unit selection retains the existing unit focus. |
| Lifecycle and isolation | PASS | Initialize, +10m, Play, Pause, Reset and dataset switching passed. The isolation test checked unchanged live time, grid, RNG state and crew records. |
| Attribute handling and zero fire | PASS | Missing fuel moisture produced a caution. The zero-fire upload with an extra column had no burning units or links. The independent ignition capability is explicitly unavailable. |
| Regression and build | PASS | 69 Python tests passed with four warnings. Two Node adapter tests passed. The production build passed with a bundle-size warning. |
| Browser acceptance | PASS | The regional Chromium suite completed on the development server and production preview without page errors, including mobile width. The separate legacy fault-injection script was updated for the new selectors but was not rerun. |
| Independent environmental ignition | UNVERIFIED | The command engine only predicts spread from existing fire. No independent ignition predictions are emitted. |
| Prevention and operational effectiveness | PARTIAL | Preventive staging is advice only. Suppression targets active cells. The historical comparison predates this revision. No new performance improvement or real-world effectiveness is claimed. |

The command path requires a 64 × 64 grid with 100 m spacing for simulation. Accessibility models ground routes, mapped water and fire barriers, without aircraft flight, road restrictions or slope-dependent movement speeds. Three seeded runs give coarse reach evidence. They are not a calibrated probability model. Thermal reconstruction estimates the current state from incomplete observations. A dataset initial state does not establish field observation.

## Reproduction and evidence

Run the backend suite from the backend directory with `py -3.13 -m pytest -q tests`. From the frontend directory run `node --test src/utils/organizerAdapter.test.mjs` and `npm run build`. With the API on port 8000, run `regional_acceptance.py` with Playwright Chromium. The default frontend is port 5173. Set FIRELINE_URL to use another local preview.

- [Backend regression log](regional-regression.log), [adapter tests](regional-adapter-check.log), [build](regional-build-check.log), [production browser log](regional-final-browser.log), [development browser log](regional-sync-browser.log)
- [Selected network](regional-evidence/sync-network.png), [two-front fixture](regional-evidence/sync-two-fronts.png), [No Dispatch](regional-evidence/sync-no-dispatch.png), [missing moisture](regional-evidence/sync-partial.png), [zero fire](regional-evidence/sync-zero.png)

## Files changed since the checkpoint

- [acceptance.py](acceptance.py)
- [backend/app/services/command.py](backend/app/services/command.py)
- [backend/app/services/organizer_simulation_service.py](backend/app/services/organizer_simulation_service.py)
- [backend/tests/test_command_intelligence.py](backend/tests/test_command_intelligence.py)
- [frontend/src/Command.tsx](frontend/src/Command.tsx)
- [frontend/src/components/CommandIntelligence.tsx](frontend/src/components/CommandIntelligence.tsx)
- [frontend/src/components/Terrain3D.tsx](frontend/src/components/Terrain3D.tsx)
- [frontend/src/components/intelligence.css](frontend/src/components/intelligence.css)
- [regional_acceptance.py](regional_acceptance.py)
- [REGIONAL-INTELLIGENCE.md](REGIONAL-INTELLIGENCE.md)
