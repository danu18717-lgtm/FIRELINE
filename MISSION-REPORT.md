# FIRELINE · Mission 01 implementation and evaluation

## Results on the organizer dataset

CAL01 checkpoint 30 begins with 143 estimated active cells. Each cell covers one hectare. The operational logistic propagation model was used throughout. Each strategy starts from an independent copy of the same fire, crew, weather and random generator state. Comparisons replay the same timestamped weather. They do not change live sessions. Each strategy uses the same seed per pair, although diverging fronts consume random draws in different orders.

### 60 minutes · mean across seeds 42, 43 and 44

| Strategy | Affected ha | Burned out ha | Active ha | Travel km | Capacity used in cells |
|---|---:|---:|---:|---:|---:|
| No dispatch | 1,569.0 | 928.7 | 640.3 | 0 | 0 |
| Nearest | 1,479.7 | 875.7 | 596.0 | 8.58 | 8 |
| Priority | 1,559.0 | 928.7 | 625.3 | 18.96 | 5 |
| Optimized | 1,510.7 | 907.7 | 596.0 | 15.12 | 7 |
| Frontline | 1,490.0 | 886.0 | 596.0 | 8.68 | 8 |

Nearest reduced mean affected area by 89.3 ha (5.69%) compared with no dispatch. No run reached zero active cells in this window. Nearest remains the default. [Raw results](paired-CAL01.json)

### 720 minutes · seed 42 only

| Strategy | Affected ha | Burned out ha | Zero active cells, min | Travel km | Capacity used in cells |
|---|---:|---:|---:|---:|---:|
| No dispatch | 3,488 | 3,488 | 450 | 0 | 0 |
| Nearest | 3,406 | 3,360 | 480 | 40.22 | 46 |
| Priority | 3,356 | 3,327 | 450 | 108.86 | 29 |
| Optimized | 3,396 | 3,351 | 490 | 51.46 | 45 |
| Frontline | 3,252 | 3,206 | 470 | 36.03 | 46 |

Frontline affected 236 fewer hectares than no dispatch (6.77%). Against Nearest it saved 154 ha, used the same suppression capacity, travelled 4.19 km less and reached zero active cells 10 minutes sooner. No dispatch reached zero active cells 20 minutes earlier than Frontline through natural burnout. This single seed cannot establish strategy superiority. The 360-minute run had active fire in every strategy. [360-minute results](paired-CAL01-360.json) · [720-minute results](paired-CAL01-720.json)

## Data and simulation

Mountain Test is a user-provided demonstration. Organizer is the core evidence dataset. Synthetic training is explicitly selectable. The command service accepts CSV or archives and validates the 64 × 64 grid and spacing where coordinates exist. When coordinates are missing it documents the 100 m convention. It de-duplicates cell coordinates, converts feet, normalizes moisture, estimates partial moisture gaps by cover or median, and blocks invalid fuel cells. Thermal and weather packets must have both event and availability timestamps at or before the cutoff. Estimated burning comes from the thermal reconstruction, not calibration truth. Each subsequent state is simulated.

Each ten-minute transition processes assigned crew movement and suppression before stochastic eight-neighbor propagation and burnout. The physics option uses fuel, moisture, slope and wind projection. Operational ML uses those predictors and cell distance. Adaptive ML accepts missing features when the saved validation subset average precision is at least 0.25 and the data support a burnability mask. The engine choices are separate. The command path does not average physics and ML scores.

Weather updates after each step for the next decision. Station interpolation uses inverse-distance weighting. Temperature and humidity are displayed where measured, not added as unsupported propagation features. Wind enters propagation directly. Base moisture stays fixed for station-only datasets. The training weather timeline supplies the 60% dead-fuel and 40% base-moisture blend used by the scenario generator. Future readings never enter the current ensemble forecast. Held readings can become stale.

The spread overlay counts visits to newly ignited cells in three seeded unsuppressed forecasts. The strongest contributing adjacent cell supplies one parent per realized ignition. Chains link currently burning source regions to destinations, preserving intermediate crossings. Upcoming units exclude active regions. Scores are simulated reach counts, not calibrated probabilities. Each regional tile uses a denominator of 256 cells and separates extinguished cells from natural burnout.

Ignition susceptibility uses the supplied random forest with complete synthetic scenario inputs, a stated no-lightning condition and the generator's access proxy from settlement and road distances. Non-vegetated and previously affected cells are masked. The overlay never starts fires. Predictions are unavailable on Mountain Test and Organizer because the required feature set is absent. Manual starts are restricted to compatible terrain without existing fire observations.

## Validation and decision rules

Recorded held-out operational ROC AUC is 0.8455, AP 0.6155 and F1 0.5844. Adaptive test ROC AUC is 0.8319 and AP 0.5751. Synthetic ignition validation ROC AUC is 0.779 and F1 is only 0.0537, so interpret the ignition layer cautiously. These are classifier metrics, not evidence of real-world containment effectiveness.

Regional points combine 2.5 times active cells, 1.8 times expected 30-minute growth, 60-minute growth, 10 times vulnerability, 1.5 times outbound spread, 5 times exposed growth near infrastructure and a capped opportunity term discounted by travel time. Unavailable evidence contributes no points.

Eligible crews have speed, capacity and zero cooldown. Shortest paths avoid mapped water, transit through burning cells and blocked diagonal corners. Nearest minimizes travel distance greedily. Priority trades travel time against regional score. Optimized uses joint matching with capacity-weighted priority. Frontline combines normalized adjacent forecast exposure (55%) and regional priority (45%) and discounts this benefit by travel time. Crew-to-target matching uses distinct reachable active cells. Prevention remains advisory. The system does not simulate real aircraft, slope-dependent crew speed, arbitrary water-to-cell conversion or emergency operations.

Affected area includes active, burned-out and extinguished cells. One suppression consumes one cell of capacity. Time to zero includes natural burnout. A missing time means the fire remained active at the cutoff. CSV rows give the time series of affected area and repeat the trial's terminal metrics. The software is designed for local simulation and evaluation only.
