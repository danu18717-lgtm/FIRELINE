# Dataset provenance

## 1 · Historical real-world research

Huot, Hu, Goyal, Sankar, Ihme and Chen describe [Next Day Wildfire Spread](https://doi.org/10.1109/tgrs.2022.3192974). The [Kaggle distribution](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) lists CC BY 4.0. Daily US remote-sensing patches combine fire masks, elevation, vegetation, weather and human activity at 1 km. The target is next-day fire presence. FIRELINE's [historical preprocessor](../backend/historical_ml_v8/fireline/preprocessing.py) screens inputs and normalizes features with stored statistics. The task and fields correspond to this research. No raw archive checksum or notebook establishes the exact source release for V8. The historical raw corpus is not bundled.

## 2 · Organizer package

[Organizer files](../organizer_dataset/) are attributed to the event supply by project records. External download and grant of reuse were not supplied. Terrain, resources, weather, thermal packets, checkpoints and calibration truth support 64 × 64 simulations at 100 m and ten-minute steps. [Normalization](../backend/app/services/organizer_dataset_service.py) handles sensor values and wind units. Historical transition rows predict next-step ignition after deduplication and scenario separation. Calibration truth is for evaluation. The name historical does not prove observations came from a real incident.

## 3 · Synthetic training and evaluation

[Training Dataset v2](../Fireline_Training_Dataset_v2/README.md) includes its [generator](../Fireline_Training_Dataset_v2/generate_fireline_dataset.py). Project package, seed 2026, individual authorship and external license unspecified. Fuel, slope, land cover, moisture, weather and fire states share a 100 m grid and ten-minute clock. Clean layers and deliberately messy examples serve different purposes. The [training manifest](../Fireline_Training_Dataset_v2/training/manifest.json) assigns S1/S2/S4 to training, S3 to validation and S5 to test. Ignition and next-step spread labels share one terrain. Weather cycles after 144 steps. This limits geographic independence.

## 4 · Functional demonstration

[Mountain Test](../FIRELINE_Mountain_Test/) is the user-supplied demonstration package. Treat it as a synthetic functional fixture. Its generator, author, field provenance and redistribution terms are unverified. The organizer-compatible terrain, station packets and resources use the same 100 m and ten-minute command interface. Checkpoint reconstruction supports display and rollout. No separate training split or ground-truth validation is claimed.

## 5 · Custom inputs

[Upload processing](../backend/app/services/dataset_service.py) accepts user data subject to schema checks. Source, rights, spacing, time step, attributes and targets depend on the uploader. [Compatibility checks](../backend/app/services/attribute_compatibility_service.py) distinguish supported features. A terrain-only preview supplies no fire labels. No private upload cache is included. No training or independent evaluation is inferred from an upload.
