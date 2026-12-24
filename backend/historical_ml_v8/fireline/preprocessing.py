
import json
import numpy as np

from pathlib import Path
from scipy.ndimage import convolve, distance_transform_edt


class FirelinePreprocessor:

    GRID_SIZE = 64

    RAW_FEATURES = [
        "elevation",
        "NDVI",
        "erc",
        "pdsi",
        "population",
        "pr",
        "sph",
        "th",
        "tmmn",
        "tmmx",
        "vs",
        "PrevFireMask"
    ]

    EXPECTED_CHANNELS = [
        "elevation",
        "terrain_slope",
        "ndvi",
        "erc",
        "pdsi",
        "log_population",
        "precipitation",
        "specific_humidity",
        "wind_sin",
        "wind_cos",
        "temperature_min",
        "temperature_max",
        "wind_speed",
        "temperature_range",
        "previous_fire",
        "previous_fire_valid",
        "neighbor_fire_density",
        "distance_to_fire",
        "environmental_anomaly"
    ]

    def __init__(self, config_path):

        with open(config_path) as f:
            self.config = json.load(f)

        self.params = self.config["feature_parameters"]
        self.bounds = self.config["screening_bounds"]

        self.feature_channels = self.config["feature_channels"]

        if self.feature_channels != self.EXPECTED_CHANNELS:
            raise ValueError("Feature channel ordering mismatch")

        normalization = self.config["normalization"]

        self.mean = np.asarray(
            normalization["mean"],
            dtype=np.float32
        ).reshape(19, 1, 1)

        self.std = np.asarray(
            normalization["std"],
            dtype=np.float32
        ).reshape(19, 1, 1)

        if not np.isfinite(self.mean).all():
            raise ValueError("Invalid normalization means")

        if not np.isfinite(self.std).all():
            raise ValueError("Invalid normalization scales")

        if np.any(self.std <= 0):
            raise ValueError("Nonpositive normalization scale")

        self.wind_strength = float(
            self.params["th"]["circular_strength"]
        )

    def _imputation_value(self, name):

        params = self.params[name]

        if isinstance(params, (int, float)):
            return float(params)

        for key in [
            "imputation_value",
            "impute_value",
            "median",
            "circular_mean",
            "mean"
        ]:

            if key in params:
                return float(params[key])

        raise KeyError(
            f"No imputation value available for {name}"
        )

    def _invalid(self, values, name):

        lower, upper = self.bounds[name]

        invalid = ~np.isfinite(values)

        if lower is not None:
            invalid |= values < lower

        if upper is not None:
            invalid |= values > upper

        return invalid

    def transform(self, raw, quantize=True):

        missing = [
            name for name in self.RAW_FEATURES
            if name not in raw
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        fields = {}

        for name in self.RAW_FEATURES:

            values = np.asarray(
                raw[name],
                dtype=np.float32
            )

            if values.shape != (64, 64):

                raise ValueError(
                    f"{name}: expected (64, 64), "
                    f"received {values.shape}"
                )

            fields[name] = values.copy()

        anomaly = np.zeros(
            (64, 64),
            dtype=bool
        )

        # Temperature pair screening

        invalid_temperature = (
            self._invalid(fields["tmmn"], "tmmn") |
            self._invalid(fields["tmmx"], "tmmx") |
            (fields["tmmn"] > fields["tmmx"])
        )

        anomaly |= invalid_temperature

        fields["tmmn"][invalid_temperature] = (
            self._imputation_value("tmmn")
        )

        fields["tmmx"][invalid_temperature] = (
            self._imputation_value("tmmx")
        )

        # Small negative precipitation correction

        small_negative = (
            (fields["pr"] < 0) &
            (
                fields["pr"] >=
                self.config[
                    "small_negative_precipitation_threshold"
                ]
            )
        )

        anomaly |= small_negative
        fields["pr"][small_negative] = 0

        # Environmental screening and imputation

        invalid_wind = self._invalid(
            fields["th"], "th"
        )

        for name in [
            "elevation",
            "NDVI",
            "erc",
            "pdsi",
            "population",
            "pr",
            "sph",
            "th",
            "vs"
        ]:

            invalid = self._invalid(
                fields[name], name
            )

            anomaly |= invalid

            fields[name][invalid] = (
                self._imputation_value(name)
            )

        # Terrain slope

        dy, dx = np.gradient(
            fields["elevation"],
            1000.0,
            1000.0
        )

        slope = np.degrees(
            np.arctan(
                np.hypot(dx, dy)
            )
        )

        # Environmental transformations

        ndvi = fields["NDVI"] / 10000.0

        population = np.log1p(
            fields["population"]
        )

        wind_radians = np.deg2rad(
            fields["th"]
        )

        wind_sin = np.sin(wind_radians)
        wind_cos = np.cos(wind_radians)

        if self.wind_strength < 0.1:

            wind_sin[invalid_wind] = 0
            wind_cos[invalid_wind] = 0

        temperature_min = (
            fields["tmmn"] - 273.15
        )

        temperature_max = (
            fields["tmmx"] - 273.15
        )

        temperature_range = (
            temperature_max - temperature_min
        )

        # Previous fire state

        previous = fields["PrevFireMask"]

        previous_valid = np.isin(
            previous, [0, 1]
        ).astype(np.float32)

        previous_fire = (
            previous == 1
        ).astype(np.float32)

        kernel = np.ones(
            (3, 3),
            dtype=np.float32
        )

        kernel[1, 1] = 0

        burning_neighbors = convolve(
            previous_fire,
            kernel,
            mode="constant",
            cval=0
        )

        observed_neighbors = convolve(
            previous_valid,
            kernel,
            mode="constant",
            cval=0
        )

        neighbor_density = np.divide(
            burning_neighbors,
            observed_neighbors,
            out=np.zeros_like(burning_neighbors),
            where=observed_neighbors > 0
        )

        if np.any(previous_fire):

            distance_to_fire = (
                distance_transform_edt(
                    previous_fire == 0
                )
            )

        else:

            distance_to_fire = np.full(
                (64, 64),
                np.hypot(63, 63),
                dtype=np.float32
            )

        # Exact feature channel order

        X = np.stack([
            fields["elevation"],
            slope,
            ndvi,
            fields["erc"],
            fields["pdsi"],
            population,
            fields["pr"],
            fields["sph"],
            wind_sin,
            wind_cos,
            temperature_min,
            temperature_max,
            fields["vs"],
            temperature_range,
            previous_fire,
            previous_valid,
            neighbor_density,
            distance_to_fire,
            anomaly.astype(np.float32)
        ]).astype(np.float32)

        X = (
            (X - self.mean) / self.std
        ).astype(np.float32)

        # Match training tensor storage precision.

        if quantize:

            X = X.astype(
                np.float16
            ).astype(np.float32)

        if X.shape != (19, 64, 64):
            raise ValueError("Invalid output shape")

        if not np.isfinite(X).all():
            raise ValueError("Nonfinite processed features")

        return X
