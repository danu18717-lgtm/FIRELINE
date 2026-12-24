import type {
  DatasetDetail,
  FireEventSummary,
  HealthResponse,
  MLPredictionResponse,
  ScenarioContext,
  WeatherInput,
} from "../types/fireline";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.message || err.detail || msg;
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const firelineApi = {
  trainingDataset: async () => {
    const ref = await request<{dataset_id:string}>("/command/reference/Fireline_Training_Dataset_v2");
    return request<DatasetDetail>(`/datasets/${ref.dataset_id}`);
  },
  getHealth: () => request<HealthResponse>("/health"),

  registerDatasetDirectory: (directoryPath: string, name: string) =>
    request<DatasetDetail>(
      `/datasets/register-directory?directory_path=${encodeURIComponent(
        directoryPath
      )}&name=${encodeURIComponent(name)}`,
      { method: "POST" }
    ),

  listScenarios: (datasetId: string) =>
    request<string[]>(`/datasets/${datasetId}/scenarios`),

  listEvents: (datasetId: string) =>
    request<FireEventSummary[]>(`/datasets/${datasetId}/events`),

  initializeScenario: (
    datasetId: string,
    scenarioId: string,
    eventId: string | null
  ) =>
    request<ScenarioContext>("/scenarios/initialize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: datasetId,
        scenario_id: scenarioId,
        event_id: eventId,
        random_seed: 42,
      }),
    }),

  predictRisk: (
    task: "ignition" | "propagation" | "vulnerability",
    payload: {
      elevation_grid: number[][];
      vegetation_grid: number[][];
      moisture_grid: number[][];
      fire_grid: number[][];
      asset_value_grid: number[][] | null;
      weather: WeatherInput;
    }
  ) =>
    request<MLPredictionResponse>(`/ml/predict/${task}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  initializeSimulation: (payload: {
    random_seed: number;
    fire_grid: number[][];
    elevation_grid: number[][];
    vegetation_grid: number[][];
    moisture_grid: number[][];
    weather: WeatherInput;
    agents: unknown[];
  }) =>
    request<{ simulation_step: number; fire_grid: number[][]; metrics: Record<string, number> }>(
      "/simulation/initialize",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),

  stepSimulation: (steps: number = 1, weatherOverride?: WeatherInput | null) =>
    request<{ simulation_step: number; fire_grid: number[][]; metrics: Record<string, number> }>(
      "/simulation/step",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ steps, weather_override: weatherOverride ?? null }),
      }
    ),

  setStrategy: (strategy: string) =>
    request<{ strategy: string }>(
      `/simulation/strategy?strategy=${encodeURIComponent(strategy)}`,
      { method: "POST" }
    ),

  applyActions: (
    actions: Array<{ action_type: string; target_row: number; target_col: number; radius_cells: number }>
  ) =>
    request<{ simulation_step: number; fire_grid: number[][]; metrics: Record<string, number> }>(
      "/simulation/actions",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(actions),
      }
    ),

  resetSimulation: () =>
    request<{ simulation_step: number; fire_grid: number[][]; metrics: Record<string, number> }>(
      "/simulation/reset",
      { method: "POST" }
    ),

  getRegionalIntelligence: (forecastHorizonMin = 60) =>
    request<any>(`/simulation/regional-intelligence?forecast_horizon_min=${forecastHorizonMin}`),

  runAiIgnition: (payload: { ignition_risk_grid: number[][]; vegetation_grid: number[][]; seed?: number; risk_scale?: number }) =>
    request<any>("/simulation/ai-ignition", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  runManualIgnition: (payload: { cells: { row: number; col: number }[]; vegetation_grid?: number[][] }) =>
    request<any>("/simulation/manual-ignition", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  explainIgnition: (payload: {
    ignition_risk_grid: number[][];
    elevation_grid: number[][];
    vegetation_grid: number[][];
    moisture_grid: number[][];
    weather: Record<string, number>;
    row?: number;
    col?: number;
    unit_id?: string;
  }) =>
    request<any>("/ml/explain/ignition", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
