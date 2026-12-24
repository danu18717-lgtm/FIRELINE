# FIRELINE command overview | 22 December 2026

**Ready for a supervised demonstration of the organizer workflow. 12 cases passed and one was partial because synthetic dispatch uses a different capacity unit.** This is a simulation. The scores and three-run forecasts have not been validated for emergency deployment.

## Audit and implementation

The project had no Git repository. The source checkpoint is `797ebc74714c32749046af512abac9730843d4d8`. It covers the changed pre-existing source files, not local training data, dependencies or model binaries. Implementation commit `97f0636` contains the code and browser tests. The [source patch](FIRELINE-changes.patch) includes the implementation and tests. It applies to the checkpoint in the existing project. No trained artifact was changed.

| Before | Current command overview |
|---|---|
| Filename checks, a fixed organizer path and a default scenario could select unrelated measurements. Missing values could become constant terrain, fuel or wind. | The registry ID returned by upload selects the source tables. The command service identifies table roles by columns, normalizes measurements and selects real scenario and checkpoint options. Terrain remains visible without an initial fire. |
| Historical columns and aliases could inflate or depress completeness. Partial inference repeatedly loaded models. | Five transition inputs determine completeness. The operational model is the default for five. Adaptive ML uses the stored subset average precision threshold of 0.25, missing values and batched inference. Other constraints include a usable grid, burnability and a fire state. |
| Initialization could move crews before step zero. The forecast could use physics regardless of the engine selected. Global state could leak between runs. | Initialization snapshots untouched resources. A versioned session owns the random stream, grids and crews. Forecast and propagation share the selected engine. A stale or repeated step returns HTTP 409. Pause allows an in-flight step to finish. |
| Recorded metrics and a suppression ratio could be mistaken for current conditions. | The panel counts actual cell states. One supported simulation cell is one hectare. Suppression shows cumulative area directly treated. Burned-out area excludes suppression. The dashboard makes no claim about perimeter containment. |
| A rendering fault could take down the dashboard. The 3D surface rebuilt geometry on fire changes. | The primary forest, regional table, resource table and attributes have separate recovery boundaries. Terrain geometry persists, fire markers use instancing, and the command scene redraws on demand. The dedicated synthetic analysis workspace remains available. |

## Browser acceptance

Headless Chromium used the production build and a local FastAPI server. [Lifecycle log](evidence/final.log) covers the main controls. [Dataset log](evidence/datasets.log) supersedes its synthetic results after enabling validated adaptive inference for the training set. [Archive and forest log](evidence/forest.log) covers the original upload and controlled visual changes. Values below describe these runs, not estimates of real-world accuracy.

| Case | Expected | Observed and evidence | Verdict |
|---|---|---|---|
| A · Organizer | Load the complete ZIP and run the full model. | Original ZIP gave 5/5 and Operational ML. CAL01 at step 18 reached 256 active and 311 affected after 10 minutes. [Archive run](evidence/forest.log) | PASS |
| B · Extras | Ignore unrelated fields and paths. | Renamed nested CSVs with an unrelated column gave 5/5. The same CAL01 step produced 256 active and 311 affected. The panel listed the extra column. [Upload run](evidence/datasets.log) | PASS |
| C · Partial | Use an eligible subset and recommend the actual missing input. | Removing fuel moisture produced 4/5, Adaptive ML and 223 active cells after 10 minutes. The amber notice reported subset AP 0.4918 and a measured +0.0224 validation AP difference for adding moisture. No accuracy guarantee. [Upload run](evidence/datasets.log) | PASS |
| D · Terrain only | Generate terrain without inventing prediction or fire. | An elevation ramp rendered without trees or fire. Initialize was disabled. Fire metrics were unavailable and the panel identified fuel, weather and fire-state needs. [Terrain](evidence/terrain.png) | PASS |
| E · Synthetic | Use the existing training event and its resources. | S1/E001 loaded three active cells, advanced to five with Adaptive ML and displayed six base locations. The command view does not convert litres to suppression cells. Its synthetic units remain at base. [Training view](evidence/Fireline_Training_Dataset_v2.png) | PARTIAL |
| F · Switching | Clear terrain, fire, resources, time and engine. | Organizer → synthetic → organizer restored the 99-cell initial state, six available crews and Operational ML at zero minutes. [Organizer](evidence/organizer_dataset.png) and [switch log](evidence/datasets.log) | PASS |
| G · Three steps | Advance once per click without overlap. | BLIND01 at checkpoint 18 advanced to 10, 20 and 30 minutes with 200, 297 and 407 active cells. At 30 minutes, 407 active + 193 burned out + 6 suppressed = 606 affected. [Command view](evidence/command.png) | PASS |
| H · Play, Pause, Reset | Run, stop and reproduce the checkpoint. | Play advanced to 40 minutes. Pause showed 476 active. Reset returned to zero minutes, 99 active and six available crews. [Lifecycle log](evidence/final.log) | PASS |
| I · Engines | Initialize and advance every supported engine. | First BLIND01 steps gave 142 active for physics, 200 for Operational ML and 201 for Adaptive ML. [Lifecycle log](evidence/final.log) | PASS |
| J · Regions and resources | Rank 16 zones, select a region and track six crews. | The browser asserted 16 rows, six crews and selected-row highlighting. [Selecting U11](evidence/region-view.png) focused the scene and highlighted its map label. U11 led initially with 13 active, 41% coverage and 150.67 expected new cells in 60 minutes. U1 moved from (0,0) to (10,0), travelled 1,000 m, suppressed one cell and retained seven capacity cells. [Command view](evidence/command.png) | PASS |
| K · Camera | Verify zoom, tilt, rotation, pan, height, presets and fit. | Captures changed after [zoom](evidence/zoom.png), [Shift-wheel](evidence/tilt.png), [rotation](evidence/left.png), [pan](evidence/right.png), [top-down](evidence/topdown.png), [height](evidence/camera.png) and [Fit Terrain](evidence/fit.png). [Drone](evidence/drone-view.png), [ground](evidence/ground-view.png) and [fire](evidence/fire-view.png) also rendered distinct views. | PASS |
| L · Recovery | Reject invalid responses and isolate a failed component. | A malformed environment response showed Retry and recovered. An injected regional render fault left the forest visible and allowed a step. Retry section restored 16 rows. [Recovery log](evidence/datasets.log) | PASS |
| M · Feedback | Show processing, progress, pause and input cautions. | Browser-observed status changes included upload, review, generation, initialization, running, advancing and paused. Missing moisture produced a specific caution. [Status trace](evidence/final.log) | PASS |

## Additional checks

- Scenario and checkpoint changes selected CAL01 at step 30 and reconstructed 143 active cells. No dispatch kept six crews available and suppressed zero cells. The original archive also advanced with nearest, priority and optimized strategies. These checks establish execution, not comparative effectiveness.
- Controlled CSV uploads changed only the elevation from a [flat plane](evidence/flat.png) to a [300 m ridge](evidence/ridge.png), then changed vegetation from zero to 0.95 on the [same ridge](evidence/trees.png). The resulting geometry and tree coverage visibly changed. The [390 px layout](evidence/mobile.png) measured 390 px across. It was tested in Chromium emulation.
- Organizer tree density uses fuel as a labelled proxy. Vegetation instances are illustrative. The organizer preview estimated 130 moisture gaps using cover or dataset medians. Invalid fuel cells are excluded from spread. Weather is reconstructed at the checkpoint and held fixed. Coverage describes checkpoint observations, not fresh readings at every step. Action cues are heuristics.
- The [backend suite](evidence/backend-results.log) passed 62 tests with four dependency deprecation warnings. The adaptive regression now verifies a single eight-row inference batch with measured values. HTTP tests cover resource serialization, session conflicts and regional parity. Both [frontend adapter tests](evidence/adapter.log) passed. [TypeScript and Vite](evidence/build.log) passed with a large-chunk warning.
- Simulation supports the organizer 64 × 64, 100 m convention. Other complete rectangular elevation grids are resampled for visual preview. Sparse, irregular and arbitrary file formats are not generally supported. The dashboard accepts tabular CSV, JSON and ZIP. Terrain-column extras are listed separately from predictive inputs. The service keeps up to 24 sessions in memory per process. A restart or eviction requires initialization again.
- The browser tests used the local production preview on port 5198 and backend on 8018. Normal local startup uses [start_fireline.ps1](start_fireline.ps1) with Python 3.13, installed backend requirements and frontend dependencies. The browser runners [acceptance.py](acceptance.py), [camera_acceptance.py](camera_acceptance.py) and [forest_acceptance.py](forest_acceptance.py) use Playwright Chromium, pandas and the FIRELINE_URL environment variable to target another running instance. The backend suite runs from the backend directory with `py -3.13 -m pytest tests -q`. The frontend build runs from the frontend directory with `npm run build`.


## Changed files

- [acceptance.py](acceptance.py)
- [backend/app/api/routes.py](backend/app/api/routes.py)
- [backend/app/config.py](backend/app/config.py)
- [backend/app/services/attribute_compatibility_service.py](backend/app/services/attribute_compatibility_service.py)
- [backend/app/services/command.py](backend/app/services/command.py)
- [backend/app/services/organizer_containment_service.py](backend/app/services/organizer_containment_service.py)
- [backend/app/services/organizer_regional_intelligence.py](backend/app/services/organizer_regional_intelligence.py)
- [backend/app/services/organizer_simulation_service.py](backend/app/services/organizer_simulation_service.py)
- [backend/app/services/sensor_fusion_service.py](backend/app/services/sensor_fusion_service.py)
- [backend/app/services/unified_propagation_service.py](backend/app/services/unified_propagation_service.py)
- [backend/app/services/weather_reconstruction_service.py](backend/app/services/weather_reconstruction_service.py)
- [backend/tests/test_command.py](backend/tests/test_command.py)
- [backend/tests/test_phase21b_unified.py](backend/tests/test_phase21b_unified.py)
- [camera_acceptance.py](camera_acceptance.py)
- [forest_acceptance.py](forest_acceptance.py)
- [frontend/src/App.tsx](frontend/src/App.tsx)
- [frontend/src/Command.tsx](frontend/src/Command.tsx)
- [frontend/src/api/client.ts](frontend/src/api/client.ts)
- [frontend/src/command.css](frontend/src/command.css)
- [frontend/src/components/Terrain3D.tsx](frontend/src/components/Terrain3D.tsx)
- [frontend/src/main.tsx](frontend/src/main.tsx)
- [frontend/src/types/fireline.ts](frontend/src/types/fireline.ts)
- [start_fireline.ps1](start_fireline.ps1)
