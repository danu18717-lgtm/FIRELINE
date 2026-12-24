# Fireline Synthetic Dataset (Ooty Hacks 2026, Mission 01)

**All data in this package are SYNTHETIC.** They are generated, not measured. They generalise the layers that the surveyed public datasets (Next Day Wildfire Spread, WildfireSpreadTS, Cell2Fire inputs) have in common, and are laid out on your problem statement's grid: **64 x 64 cells, 100 m per cell (1 ha), 10-minute time steps.** Use this package to build and test your pipeline. Swap in the organisers' core datasets for the final run, because they are mandatory.

Reproduce everything: `python generate_fireline_dataset.py --seed 2026 --out .` (needs only numpy and pandas).

## Folder layout
- `data/` clean files
- `raw_messy/` deliberately dirty copies of two files, for practising preprocessing (ground truth is in `data/`)
- `generate_fireline_dataset.py` generator, seed 2026

## Conventions
- `cell_id = row * 64 + col`. Row 0 is the northern edge; col 0 is the western edge.
- `wind_direction_from_deg` is the compass bearing the wind blows FROM (270 = from the west, so fire is pushed east).
- `aspect_deg` is the compass bearing the slope faces (downhill direction).
- One step = 10 minutes. 144 steps = 24 hours.

## data/static_layers.csv (4,096 rows, one per cell)
cell_id, row, col, x_m, y_m; elevation_m; slope_deg; aspect_deg; fuel_type_code (0 non_fuel, 1 grass, 2 shrub, 3 mixed_forest, 4 dense_forest, 5 plantation) and fuel_type; vegetation_density (0 to 1); canopy_cover (0 to 1); fuel_load_kg_m2; base_moisture_pct; is_water, is_road, is_settlement (flags); dist_to_road_m, dist_to_settlement_m; asset_value (settlement 100, plantation 8, other fuel 2, non-fuel 0; use it to prioritise high-value regions).

## data/weather_scenarios.csv (5 scenarios x 144 steps = 720 rows)
scenario_id, scenario_name, step, timestamp, temperature_c, relative_humidity_pct, wind_speed_ms, wind_direction_from_deg, precipitation_mm_10min, dead_fuel_moisture_pct (equilibrium moisture with a one-hour lag, raised by rain).
Scenarios: S1 calm_moderate; S2 dry_windy; S3 wind_shift (wind turns 90 degrees at step 70, tests adaptability); S4 hot_dry_gusty; S5 light_rain (rain from step 60 to 85).

## data/fire_events.csv (60 simulated fires) and data/fire_event_burn_maps.csv
Events: event_id, weather_scenario, start_step (where in the 24 h weather the fire begins), n_ignitions, ignition_cells, burned_cells, burned_area_ha, duration_steps, duration_hours, asset_cells_burned, max_spread_cells_per_step.
Burn maps (long format, only burned cells): event_id, cell_id, ignition_step (steps since event start), burnout_step. Use them as spread labels, for validating a simulator, or as unsuppressed baseline fires.
Labels come from a stochastic 8-neighbour cellular automaton: spread probability per burning neighbour = base rate x fuel factor x vegetation x moisture factor x wind factor (exponential in wind speed times the cosine to the wind direction) x slope factor (faster uphill) x distance factor, reduced in rain. Cells burn for 2 to 16 steps depending on fuel. Fires run up to 96 steps or until they die out. Burned area ranges from 1 to 532 ha (median about 36 ha).

## data/ignition_training.csv (20,000 rows)
Sampled (cell, scenario, step) records with static and weather features plus lightning_flag and human_access_index, and the label `ignition` (0 or 1). About 8.5% positive. The label follows a noisy logistic rule over dryness, wind, fuel, vegetation and human access, so a model can learn it but not perfectly. The positive rate is a sampling choice, not a real-world rate.

## data/firefighting_units.csv (6 units)
unit_id, unit_type (3 ground_crew, 2 fire_engine, 1 helicopter), speed_cells_per_step, water_capacity_litres, suppression_radius_cells, suppression_prob_per_burning_cell, max_active_steps, cooldown_steps, start_row, start_col, road_bound (engines).
These values are ASSUMPTIONS for movement limits, capacity and cooldown. Replace them with the organisers' operational constraints.

## raw_messy/ (cleaning practice)
- `static_layers_raw.csv`: about 1.5% duplicate rows, missing values (elevation, slope, moisture), sentinel values (-9999 elevation, 999 slope), fuel type spelled several ways plus "unknown", and vegetation density as 0 to 1 in most rows but 0 to 100 in about 20%.
- `weather_scenarios_raw.csv`: about 2% duplicate rows, missing values, temperature in Fahrenheit for about 10% of rows and wind in km/h or mph for others (see `temp_unit` and `wind_unit`), humidity values outside 0 to 100, mixed timestamp formats (YYYY-MM-DD and DD/MM/YYYY), and an occasional text wind direction such as "NW".

## Limitations
- Terrain, fuels and weather are artificial and not calibrated to a real place. Spread behaviour is qualitatively plausible only.
- Ignition labels and fire labels come from simple rules, so models trained here can look better than on real data.
- No spotting, crown fire or smoke effects are modelled.
- Unit parameters are assumed.
