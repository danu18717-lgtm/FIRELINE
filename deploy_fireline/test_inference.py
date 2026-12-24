import sys
import time
import pandas as pd
from predict import FirelinePredictor


def main() -> int:
    try:
        predictor = FirelinePredictor()
        dummy_row = {
            "elevation_m": 2000.0,
            "slope_deg": 5.0,
            "vegetation_density": 0.5,
            "base_moisture_pct": 15.0,
            "dist_to_road_m": 100.0,
            "dist_to_settlement_m": 200.0,
            "temperature_c": 25.0,
            "relative_humidity_pct": 40.0,
            "wind_speed_ms": 3.0,
            "dead_fuel_moisture_pct": 10.0,
            "wind_direction_from_deg": 180.0,
            "aspect_deg": 90.0,
            "lightning_flag": 0,
            "human_access_index": 0.1,
            "canopy_cover": 0.3,
            "fuel_load_kg_m2": 1.2,
            "burning_neighbors": 1,
            "precipitation_mm_10min": 0.0,
        }
        df = pd.DataFrame([dummy_row])

        t0 = time.perf_counter()
        ign_pred = predictor.predict_ignition(df)
        prop_pred = predictor.predict_propagation(df)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"Stand-alone Verification Result -> Ignition Prob: {ign_pred[0]:.4f}, "
            f"Propagation Prob: {prop_pred[0]:.4f}, Latency: {elapsed_ms:.2f} ms"
        )
        print("STATUS: STANDALONE TEST INFERENCE SUCCESSFUL!")
        return 0
    except Exception as e:
        print(f"STATUS: STANDALONE TEST INFERENCE FAILED! Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
