# Architecture traceability

[Research IDs](RESEARCH_PAPERS.md) · [Evidence IDs](evidence/README.md) · [Rationale](METHODOLOGY_JUSTIFICATION.md)

Numbered rows follow the command workflow. Tests establish implemented contracts. Regional documentation describes design. Neither establishes independent field validity.

| Research reference | Methodology | FIRELINE component | Implementation evidence | Evaluation evidence | Limitations |
|---|---|---|---|---|---|
| R03, R04, R07, R08, R12 | Historical dense prediction | V5/V7 ensemble | [inference.py](../backend/historical_ml_v8/fireline/inference.py) | E01–04 | Next day only |
| R17 | Causal state reconstruction | reconstruct_fire_state | [sensor_fusion_service.py](../backend/app/services/sensor_fusion_service.py) | [test_phase19c_sensor_fusion.py](../backend/tests/test_phase19c_sensor_fusion.py) | Reading age and noise |
| R14 | Spatial wind interpolation | reconstruct_weather_fields | [weather_reconstruction_service.py](../backend/app/services/weather_reconstruction_service.py) | [test_phase19d_weather.py](../backend/tests/test_phase19d_weather.py) | Sparse observations |
| R09 | Synthetic susceptibility | susceptibility | [command_environment.py](../backend/app/services/command_environment.py) | E10–11 | Conditional overlay |
| R10, R13 | Binary transition classifier | LogisticRegression | [train_propagation.py](../backend/operational_ml/train_propagation.py) | E05–07 | Scenario-specific |
| R11 | Masked feature learning | HistGradientBoostingClassifier | [train_adaptive.py](../backend/adaptive_ml/train_adaptive.py) | E08–09 | Simulated missingness |
| Project design | 1 · Dataset-driven virtual forest | Terrain3D | [Terrain3D.tsx](../frontend/src/components/Terrain3D.tsx) | [test_phase19b_dataset_forest.py](../backend/tests/test_phase19b_dataset_forest.py) | Rendering is illustrative |
| R17 | 2 · Currently ignited units | prepare and snapshot | [command.py](../backend/app/services/command.py) | [test_phase19h_regional.py](../backend/tests/test_phase19h_regional.py) | Fixed boundaries |
| R01, R02, R10 | 3 · Fire propagation prediction | step_organizer_fire | [organizer_simulation_service.py](../backend/app/services/organizer_simulation_service.py) | E12–13 | Stochastic approximation |
| Project design | 4 · Source-to-target mapping | SpreadLedger | [organizer_simulation_service.py](../backend/app/services/organizer_simulation_service.py) | [REGIONAL-INTELLIGENCE.md](../REGIONAL-INTELLIGENCE.md) | Single strongest parent |
| Project design | 5 · Upcoming ignition units | CommandIntelligence | [CommandIntelligence.tsx](../frontend/src/components/CommandIntelligence.tsx) | E19–20 | Spread evidence only |
| Project design | 6 · Dynamic priority ranking | rank_command_regions | [organizer_regional_intelligence.py](../backend/app/services/organizer_regional_intelligence.py) | [test_phase19h_regional.py](../backend/tests/test_phase19h_regional.py) | Heuristic weights |
| R05 | Separate A* routing | plan_astar_route | [organizer_containment_service.py](../backend/app/services/organizer_containment_service.py) | [test_phase19i_containment.py](../backend/tests/test_phase19i_containment.py) | Separate from command routing |
| R06, R15 | 7 · Resource optimization | reachable_targets and plan_dispatch | [organizer_containment_service.py](../backend/app/services/organizer_containment_service.py) | E14–17 | Local objective |
| R16 context | 8 · Autonomous containment | step_organizer_containment | [organizer_containment_service.py](../backend/app/services/organizer_containment_service.py) | E15–17 | Simulated suppression |
| Project design | 9 · Continuous reassessment | tick and allocate | [command.py](../backend/app/services/command.py) | [test_scenario_evidence.py](../backend/tests/test_scenario_evidence.py) | Ten-minute decisions |
