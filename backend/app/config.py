"""Application configuration for FIRELINE backend."""

from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent


class FireStateEncoding(BaseModel):
    """Configurable fire-state encoding until confirmed with simulation teammate."""

    unburned: int = 0
    burning: int = 1
    burned: int = 2
    contained: int = 3
    water_or_non_burnable: int = 4


class CoordinateConvention(BaseModel):
    """Configurable spatial coordinate convention for 64x64 grids."""

    origin: str = "top-left"  # (row=0, col=0) is north-west
    row_axis: str = "north-to-south"
    col_axis: str = "west-to-east"
    cell_size_meters: float = 100.0
    step_duration_minutes: int = 10


class Settings(BaseModel):
    """Runtime settings for the FIRELINE FastAPI backend."""

    app_name: str = "FIRELINE — Autonomous Wildfire Simulation & Containment Intelligence"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Spatial & temporal constants
    grid_rows: int = 64
    grid_cols: int = 64
    cell_size_meters: float = 100.0
    step_duration_minutes: int = 10

    # CORS
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    cors_allow_credentials: bool = True
    cors_allow_methods: List[str] = Field(default_factory=lambda: ["*"])
    cors_allow_headers: List[str] = Field(default_factory=lambda: ["*"])

    # Paths
    models_dir: Path = BASE_DIR / "models"
    data_dir: Path = BASE_DIR / "data"
    approved_dataset_roots: List[Path] = Field(
        default_factory=lambda: [
            BASE_DIR / "data",
            BASE_DIR.parent / "Fireline_Training_Dataset_v2",
            BASE_DIR.parent / "organizer_dataset",
            BASE_DIR.parent / "FIRELINE_Mountain_Test",
        ]
    )

    # Configurable conventions
    fire_state_encoding: FireStateEncoding = Field(default_factory=FireStateEncoding)
    coordinate_convention: CoordinateConvention = Field(default_factory=CoordinateConvention)

    # Default weather units
    weather_units: Dict[str, str] = Field(
        default_factory=lambda: {
            "temperature_c": "celsius",
            "humidity_pct": "percent",
            "wind_speed_mps": "meters_per_second",
            "wind_direction_deg": "degrees_from_north",
            "precipitation_mm": "millimeters",
        }
    )


settings = Settings()
