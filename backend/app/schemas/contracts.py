"""Shared integration contracts and typed request/response schemas."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator
from app.config import settings


def validate_grid_64x64(grid: List[List[float]], name: str = "grid") -> List[List[float]]:
    """Validate that a 2D list has exact shape 64 x 64."""
    expected_rows = settings.grid_rows
    expected_cols = settings.grid_cols
    if len(grid) != expected_rows:
        raise ValueError(f"{name} must have {expected_rows} rows, got {len(grid)}.")
    for idx, row in enumerate(grid):
        if len(row) != expected_cols:
            raise ValueError(
                f"{name} row {idx} must have {expected_cols} columns, got {len(row)}."
            )
    return grid


class WeatherInput(BaseModel):
    """Standardized weather input with explicit units."""

    temperature_c: float = Field(..., description="Air temperature in Celsius")
    humidity_pct: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    wind_speed_mps: float = Field(..., ge=0.0, description="Wind speed in meters/second")
    wind_direction_deg: float = Field(
        ..., ge=0.0, le=360.0, description="Wind direction in degrees from North (0-360)"
    )
    precipitation_mm: float = Field(0.0, ge=0.0, description="Precipitation in millimeters")


class AgentState(BaseModel):
    """State of a containment agent on the 64x64 grid."""

    agent_id: str
    agent_type: str
    row: int = Field(..., ge=0, lt=settings.grid_rows)
    col: int = Field(..., ge=0, lt=settings.grid_cols)
    status: str = "idle"
    capacity: float = 1.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ContainmentAction(BaseModel):
    """A containment action applied to the simulation."""

    action_type: str
    target_row: int = Field(..., ge=0, lt=settings.grid_rows)
    target_col: int = Field(..., ge=0, lt=settings.grid_cols)
    radius_cells: int = Field(1, ge=1, le=16)
    agent_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SimulationMetrics(BaseModel):
    """Standardized metrics for wildfire simulation evaluation."""

    burned_area_ha: float = Field(..., ge=0.0)
    active_fire_cells: int = Field(..., ge=0)
    contained_cells: int = Field(..., ge=0)
    containment_rate: float = Field(..., ge=0.0, le=1.0)
    steps_elapsed: int = Field(..., ge=0)
    elapsed_minutes: int = Field(..., ge=0)
    containment_time_minutes: Optional[int] = None
    asset_damage: float = Field(0.0, ge=0.0)
    water_consumed_litres: float = Field(0.0, ge=0.0)
    agent_travel_distance_cells: float = Field(0.0, ge=0.0)
    resource_utilisation: float = Field(0.0, ge=0.0, le=1.0)
    computational_latency_ms: float = Field(0.0, ge=0.0)
    custom_metrics: Dict[str, float] = Field(default_factory=dict)


class SimulationState(BaseModel):
    """Full shared simulation state contract."""

    simulation_step: int = Field(..., ge=0)
    random_seed: int
    fire_grid: List[List[int]]
    risk_grid: Optional[List[List[float]]] = None
    elevation_grid: Optional[List[List[float]]] = None
    vegetation_grid: Optional[List[List[float]]] = None
    moisture_grid: Optional[List[List[float]]] = None
    weather: WeatherInput
    agents: List[AgentState] = Field(default_factory=list)
    containment_actions: List[ContainmentAction] = Field(default_factory=list)
    metrics: SimulationMetrics

    @field_validator("fire_grid")
    @classmethod
    def check_fire_grid(cls, v: List[List[int]]) -> List[List[int]]:
        validate_grid_64x64(v, "fire_grid")  # type: ignore[arg-type]
        return v

    @field_validator("risk_grid", "elevation_grid", "vegetation_grid", "moisture_grid")
    @classmethod
    def check_optional_grids(cls, v: Optional[List[List[float]]]) -> Optional[List[List[float]]]:
        if v is not None:
            validate_grid_64x64(v, "spatial_grid")
        return v


# --- Dataset Schemas ---


class DatasetColumnInfo(BaseModel):
    name: str
    dtype: str
    null_count: int
    sample_values: List[Any] = Field(default_factory=list)


class DatasetInspectionResponse(BaseModel):
    dataset_id: str
    filename: str
    row_count: int
    column_count: int
    columns: List[DatasetColumnInfo]
    missing_values_total: int
    duplicate_rows: int
    warnings: List[str] = Field(default_factory=list)


class DatasetMappingConfig(BaseModel):
    """Configurable mapping from arbitrary dataset columns to FIRELINE contract fields."""

    dataset_id: str
    column_mapping: Dict[str, str] = Field(
        ...,
        description="Maps dataset column names -> FIRELINE contract field names",
    )
    unit_conversions: Dict[str, str] = Field(default_factory=dict)


class DatasetMappingResponse(BaseModel):
    dataset_id: str
    mapped_fields: List[str]
    unmapped_columns: List[str]
    status: str = "configured"


# --- ML Schemas ---


class MLPredictionRequest(BaseModel):
    """Request for ignition, propagation, or vulnerability prediction."""

    elevation_grid: List[List[float]]
    vegetation_grid: List[List[float]]
    moisture_grid: List[List[float]]
    weather: WeatherInput
    fire_grid: Optional[List[List[int]]] = None
    asset_value_grid: Optional[List[List[float]]] = None

    @field_validator("elevation_grid", "vegetation_grid", "moisture_grid")
    @classmethod
    def check_grids(cls, v: List[List[float]]) -> List[List[float]]:
        return validate_grid_64x64(v, "input_grid")

    @field_validator("fire_grid")
    @classmethod
    def check_fire_grid(cls, v: Optional[List[List[int]]]) -> Optional[List[List[int]]]:
        if v is not None:
            validate_grid_64x64(v, "fire_grid")  # type: ignore[arg-type]
        return v


class MLPredictionResponse(BaseModel):
    task: str
    risk_grid: List[List[float]]
    model_version: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


# --- Simulation API Schemas ---


class SimulationInitRequest(BaseModel):
    random_seed: int = 42
    fire_grid: List[List[int]]
    elevation_grid: List[List[float]]
    vegetation_grid: List[List[float]]
    moisture_grid: List[List[float]]
    weather: WeatherInput
    agents: List[AgentState] = Field(default_factory=list)

    @field_validator("fire_grid")
    @classmethod
    def check_fire_grid(cls, v: List[List[int]]) -> List[List[int]]:
        validate_grid_64x64(v, "fire_grid")  # type: ignore[arg-type]
        return v

    @field_validator("elevation_grid", "vegetation_grid", "moisture_grid")
    @classmethod
    def check_float_grids(cls, v: List[List[float]]) -> List[List[float]]:
        return validate_grid_64x64(v, "input_grid")


class SimulationStepRequest(BaseModel):
    steps: int = Field(1, ge=1, le=500)
    weather_override: Optional[WeatherInput] = None


class BaselineVsOptimisedRequest(BaseModel):
    """Run baseline (no/minimal containment) vs optimised (multi-agent) comparison."""

    init_config: SimulationInitRequest
    horizon_steps: int = Field(..., ge=1, le=500)
    optimised_actions: List[ContainmentAction] = Field(default_factory=list)


class BaselineVsOptimisedResponse(BaseModel):
    random_seed: int
    horizon_steps: int
    baseline_metrics: SimulationMetrics
    optimised_metrics: SimulationMetrics
    area_saved_ha: float
    containment_improvement: float


# --- Phase 2: Dataset Intelligence, Spatial-Temporal & ScenarioContext Schemas ---


class DataQualityReport(BaseModel):
    """Structured data-quality report with actual counts, warnings, errors, and cleaning actions."""

    dataset_id: str
    total_rows: int
    total_columns: int
    missing_values_by_column: Dict[str, int] = Field(default_factory=dict)
    missing_values_total: int = 0
    duplicate_rows: int = 0
    conflicting_duplicates: int = 0
    invalid_dtype_columns: List[str] = Field(default_factory=list)
    out_of_range_counts: Dict[str, int] = Field(default_factory=dict)
    invalid_spatial_coordinates: int = 0
    temporal_inconsistencies: List[str] = Field(default_factory=list)
    missing_required_columns: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    cleaning_actions: List[str] = Field(default_factory=list)
    is_valid: bool = True


class DatasetSummary(BaseModel):
    dataset_id: str
    name: str
    source_type: str  # "file" or "directory"
    files: List[str] = Field(default_factory=list)
    row_count: int = 0


class DatasetDetailResponse(BaseModel):
    dataset_id: str
    name: str
    source_type: str
    files: List[str] = Field(default_factory=list)
    schemas: Dict[str, List[DatasetColumnInfo]] = Field(default_factory=dict)
    npz_keys: Dict[str, List[str]] = Field(default_factory=dict)
    quality_report: Optional[DataQualityReport] = None


class StaticTerrainGrids(BaseModel):
    """Aligned 64x64 static terrain and exposure layers."""

    elevation: Optional[List[List[float]]] = None
    slope: Optional[List[List[float]]] = None
    aspect: Optional[List[List[float]]] = None
    vegetation_density: Optional[List[List[float]]] = None
    fuel_type: Optional[List[List[float]]] = None
    fuel_load: Optional[List[List[float]]] = None
    moisture: Optional[List[List[float]]] = None
    water_barriers: Optional[List[List[int]]] = None
    road_barriers: Optional[List[List[int]]] = None
    settlement_locations: Optional[List[List[int]]] = None
    asset_values: Optional[List[List[float]]] = None


class WeatherStepRecord(BaseModel):
    """Weather state at a specific 10-minute simulation step."""

    step: int = Field(..., ge=0)
    elapsed_minutes: int = Field(..., ge=0)
    weather: WeatherInput
    wind_direction_convention: str = "degrees_from_north_clockwise"


class WeatherTimelineResponse(BaseModel):
    dataset_id: str
    scenario_id: str
    step_duration_minutes: int = 10
    total_steps: int
    timeline: List[WeatherStepRecord]


class FireEventSummary(BaseModel):
    event_id: str
    scenario_id: Optional[str] = None
    ignition_row: Optional[int] = None
    ignition_col: Optional[int] = None
    start_step: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FirefightingUnitRecord(BaseModel):
    unit_id: str
    unit_type: str
    row: int = Field(..., ge=0, lt=settings.grid_rows)
    col: int = Field(..., ge=0, lt=settings.grid_cols)
    capacity: float = 1.0
    status: str = "available"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ScenarioContext(BaseModel):
    """Unified scenario representation consumed by ML and Simulation adapters."""

    dataset_id: str
    scenario_id: str
    event_id: Optional[str] = None
    static_grids: StaticTerrainGrids
    weather_timeline: List[WeatherStepRecord] = Field(default_factory=list)
    initial_fire_grid: List[List[int]]
    available_units: List[FirefightingUnitRecord] = Field(default_factory=list)
    simulation_step: int = 0
    random_seed: int = 42
    coordinate_convention: Dict[str, Any] = Field(
        default_factory=lambda: settings.coordinate_convention.model_dump()
    )
    fire_state_encoding: Dict[str, int] = Field(
        default_factory=lambda: settings.fire_state_encoding.model_dump()
    )
    data_quality_warnings: List[str] = Field(default_factory=list)

    @field_validator("initial_fire_grid")
    @classmethod
    def check_initial_fire_grid(cls, v: List[List[int]]) -> List[List[int]]:
        validate_grid_64x64(v, "initial_fire_grid")  # type: ignore[arg-type]
        return v


class ScenarioInitFromDatasetRequest(BaseModel):
    dataset_id: str
    scenario_id: str
    event_id: Optional[str] = None
    random_seed: int = 42
