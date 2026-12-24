export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  grid_shape: [number, number];
  cell_size_meters: number;
  step_duration_minutes: number;
  engines: {
    ml: {
      available: boolean;
      loaded_models: string[];
      vulnerability_mode?: string;
    };
    simulation: {
      available: boolean;
      reason?: string;
    };
  };
}

export interface DataQualityReport {
  dataset_id: string;
  total_rows: number;
  total_columns: number;
  missing_values_total: number;
  duplicate_rows: number;
  conflicting_duplicates: number;
  invalid_spatial_coordinates: number;
  warnings: string[];
  errors: string[];
  is_valid: boolean;
}

export interface DatasetDetail {
  dataset_id: string;
  name: string;
  source_type: string;
  files: string[];
  quality_report: DataQualityReport | null;
}

export interface StaticTerrainGrids {
  land_cover?: string[][];
  fuel_density?: number[][];
  slope_deg?: number[][];
  elevation: number[][] | null;
  vegetation_density: number[][] | null;
  moisture: number[][] | null;
  water_barriers: number[][] | null;
  road_barriers: number[][] | null;
  settlement_locations: number[][] | null;
  asset_values: number[][] | null;
}

export interface WeatherInput {
  temperature_c: number;
  humidity_pct: number;
  wind_speed_mps: number;
  wind_direction_deg: number;
  precipitation_mm: number;
}

export interface WeatherStepRecord {
  step: number;
  elapsed_minutes: number;
  weather: WeatherInput;
}

export interface FireEventSummary {
  event_id: string;
  scenario_id: string | null;
  ignition_row: number | null;
  ignition_col: number | null;
  start_step: number;
}

export interface FirefightingUnit {
  unit_id: string;
  unit_type: string;
  row: number;
  col: number;
  capacity: number;
  status: string;
}

export interface ScenarioContext {
  dataset_id: string;
  scenario_id: string;
  event_id: string | null;
  static_grids: StaticTerrainGrids;
  weather_timeline: WeatherStepRecord[];
  initial_fire_grid: number[][];
  available_units: FirefightingUnit[];
  simulation_step: number;
  random_seed: number;
  data_quality_warnings: string[];
}

export interface MLPredictionResponse {
  task: "ignition" | "propagation" | "vulnerability";
  risk_grid: number[][];
  model_version: string;
  metadata: {
    latency_ms?: number;
    calibrated?: boolean;
    note?: string;
  };
}

export type MapLayer =
  | "ignition"
  | "propagation"
  | "vulnerability"
  | "elevation"
  | "vegetation"
  | "water"
  | "roads"
  | "settlements";
