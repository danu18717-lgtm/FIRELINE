# Fireline v2
Original input files retained unchanged. New training files are in training/.
- ignition.csv: deduplicated cell/scenario/step samples; split by weather scenario.
- spread.csv: candidate combustible, not-yet-ignited cells adjacent to burning cells at time t; target is ignition at t+1. Non-candidates are excluded, not negatives.
- fire_states.npz: event x 97 x 64 x 64 state tensor, event_ids and step_minutes. Use static fuel codes for barriers.
- event_summary.csv: right-censored events have unknown containment time, not zero.
- manifest.json: metadata and limitations.
Use split column, never random row splitting. Exclude identifiers, split and labels from features. Fit preprocessing on train only. Validation S3 and test S5 are weather holdouts, not independent terrain or real-world validation. Original generator repeats weather after 144 steps. Original README and generator describe the source, not the added tables. No Kaggle TFRecords were provided; no historical data incorporated. No claims of official test compatibility. Use official core datasets when released. Unit parameters are assumptions; compare intervention policies by running the same simulator with identical initial conditions and random seeds.
