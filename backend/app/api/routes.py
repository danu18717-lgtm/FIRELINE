"""FastAPI route definitions for FIRELINE."""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, File, UploadFile, HTTPException
from app.api.dependencies import (
    ai_ignition_service,
    dataset_service,
    metrics_service,
    ml_service,
    regional_forecasting_service,
    regional_intelligence_service,
    simulation_service,
)
from app.config import settings
from app.schemas.contracts import (
    BaselineVsOptimisedRequest,
    BaselineVsOptimisedResponse,
    ContainmentAction,
    DatasetInspectionResponse,
    DatasetMappingConfig,
    DatasetMappingResponse,
    MLPredictionRequest,
    MLPredictionResponse,
    SimulationInitRequest,
    SimulationState,
    SimulationStepRequest,
)

router = APIRouter()


@router.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Return backend health, spatial/temporal config, and engine availability."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "grid_shape": [settings.grid_rows, settings.grid_cols],
        "cell_size_meters": settings.cell_size_meters,
        "step_duration_minutes": settings.step_duration_minutes,
        "fire_state_encoding": settings.fire_state_encoding.model_dump(),
        "coordinate_convention": settings.coordinate_convention.model_dump(),
        "weather_units": settings.weather_units,
        "engines": {
            "ml": ml_service.status(),
            "simulation": simulation_service.status(),
        },
    }


# --- Dataset Endpoints ---


@router.post("/datasets/upload", response_model=DatasetInspectionResponse, tags=["Datasets"])
async def upload_dataset(file: UploadFile = File(...)) -> DatasetInspectionResponse:
    """Upload a CSV or JSON dataset, inspect its schema, and run quality checks."""
    content = await file.read()
    return dataset_service.ingest_file(filename=file.filename or "dataset.csv", content=content)


@router.post("/datasets/mapping", response_model=DatasetMappingResponse, tags=["Datasets"])
def configure_dataset_mapping(config: DatasetMappingConfig) -> DatasetMappingResponse:
    """Configure column mapping from an uploaded dataset to FIRELINE contract fields."""
    return dataset_service.configure_mapping(config)


# --- ML Endpoints ---


@router.get("/ml/status", tags=["ML"])
def ml_status() -> Dict[str, Any]:
    """Check ML engine and model artifact availability."""
    return ml_service.status()


@router.post("/ml/predict/ignition", response_model=MLPredictionResponse, tags=["ML"])
def predict_ignition(request: MLPredictionRequest) -> MLPredictionResponse:
    """Predict 64x64 ignition probability grid."""
    return ml_service.predict_ignition(request)


@router.post("/ml/predict/propagation", response_model=MLPredictionResponse, tags=["ML"])
def predict_propagation(request: MLPredictionRequest) -> MLPredictionResponse:
    """Predict 64x64 fire propagation risk grid."""
    return ml_service.predict_propagation(request)


@router.post("/ml/predict/vulnerability", response_model=MLPredictionResponse, tags=["ML"])
def predict_vulnerability(request: MLPredictionRequest) -> MLPredictionResponse:
    """Predict 64x64 terrain/asset vulnerability grid."""
    return ml_service.predict_vulnerability(request)


# --- Simulation Endpoints ---


@router.get("/simulation/status", tags=["Simulation"])
def simulation_status() -> Dict[str, Any]:
    """Check physics & multi-agent simulation engine availability."""
    return simulation_service.status()


def _sync_regional_intelligence(
    state: SimulationState,
    forecast_horizon_min: int = 60,
    reset_first: bool = False,
    forecast_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if reset_first:
        regional_intelligence_service.reset()
    agents_dicts = [a.model_dump() if hasattr(a, "model_dump") else dict(a) for a in state.agents]
    weather_dict = state.weather.model_dump() if hasattr(state.weather, "model_dump") else dict(state.weather)
    return regional_intelligence_service.update_from_simulation(
        fire_grid=state.fire_grid,
        step=state.simulation_step,
        elapsed_minutes=state.simulation_step * 10,
        agents=agents_dicts,
        weather=weather_dict,
        strategy=getattr(state, "strategy", "hybrid"),
        forecast_horizon_min=forecast_horizon_min,
        forecast_result=forecast_result,
    )


@router.post("/simulation/initialize", response_model=SimulationState, tags=["Simulation"])
def initialize_simulation(request: SimulationInitRequest) -> SimulationState:
    """Initialize a new 64x64 wildfire simulation episode."""
    state = simulation_service.initialize(request)
    _sync_regional_intelligence(state, reset_first=True)
    return state


@router.post("/simulation/step", response_model=SimulationState, tags=["Simulation"])
def step_simulation(request: SimulationStepRequest) -> SimulationState:
    """Advance the active simulation by N steps (10 minutes per step)."""
    state = simulation_service.step(
        steps=request.steps, weather_override=request.weather_override
    )
    _sync_regional_intelligence(state)
    return state


@router.post("/simulation/reset", response_model=SimulationState, tags=["Simulation"])
def reset_simulation() -> SimulationState:
    """Reset the active simulation to its initial state."""
    state = simulation_service.reset()
    _sync_regional_intelligence(state, reset_first=True)
    return state


@router.get("/simulation/regional-intelligence", tags=["Simulation"])
def get_regional_intelligence(forecast_horizon_min: int = 60, ensemble_mode: str = "fast") -> Dict[str, Any]:
    """Return U1-U16 regional wildfire intelligence with Monte Carlo physics ensemble forecasts."""
    try:
        state = simulation_service.get_state()
        weather_dict = state.weather.model_dump() if hasattr(state.weather, "model_dump") else dict(state.weather)
        forecast_result = regional_forecasting_service.run_ensemble_forecast(
            fire_grid=state.fire_grid,
            elevation_grid=state.elevation_grid,
            vegetation_grid=state.vegetation_grid,
            moisture_grid=state.moisture_grid,
            weather=weather_dict,
            current_elapsed_min=state.simulation_step * 10,
            horizon_min=forecast_horizon_min,
            ensemble_mode=ensemble_mode,
            base_seed=state.random_seed,
        )
        return _sync_regional_intelligence(
            state,
            forecast_horizon_min=forecast_horizon_min,
            forecast_result=forecast_result,
        )
    except Exception:
        return regional_intelligence_service.get_snapshot()


@router.post("/simulation/ai-ignition", tags=["Simulation"])
def run_ai_ignition(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Experimental Risk-Informed Ignition Simulation using Random Forest ignition risk."""
    ignition_risk_grid = payload["ignition_risk_grid"]
    vegetation_grid = payload["vegetation_grid"]
    seed = int(payload.get("seed", 104))
    risk_scale = float(payload.get("risk_scale", 0.02))
    return ai_ignition_service.simulate_ai_ignition(
        ignition_risk_grid=ignition_risk_grid,
        vegetation_grid=vegetation_grid,
        seed=seed,
        risk_scale=risk_scale,
    )


@router.post("/simulation/manual-ignition", tags=["Simulation"])
def run_manual_ignition(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create a 64x64 fire_grid with user-selected combustible cells."""
    cells = payload.get("cells", [])
    vegetation_grid = payload.get("vegetation_grid")
    fire_grid = [[0 for _ in range(64)] for _ in range(64)]
    ignited = []
    for cell in cells:
        r, c = int(cell["row"]), int(cell["col"])
        if 0 <= r < 64 and 0 <= c < 64:
            if vegetation_grid is not None and float(vegetation_grid[r][c]) <= 0.0:
                continue
            fire_grid[r][c] = 1
            ignited.append({"row": r, "col": c, "ignition_origin": "Manual ignition"})
    return {"ignited_count": len(ignited), "ignited_cells": ignited, "fire_grid": fire_grid}


@router.post("/ml/explain/ignition", tags=["ML"])
def explain_ignition(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Local feature attribution for a cell or U1-U16 geographical unit."""
    return ai_ignition_service.explain_cell_or_unit(
        ignition_risk_grid=payload["ignition_risk_grid"],
        elevation_grid=payload["elevation_grid"],
        vegetation_grid=payload["vegetation_grid"],
        moisture_grid=payload["moisture_grid"],
        weather=payload.get("weather", {}),
        row=payload.get("row"),
        col=payload.get("col"),
        unit_id=payload.get("unit_id"),
    )


@router.post("/simulation/actions", response_model=SimulationState, tags=["Simulation"])
def apply_containment_actions(actions: List[ContainmentAction]) -> SimulationState:
    """Apply multi-agent containment actions to the active simulation."""
    return simulation_service.apply_containment_actions(actions)


@router.get("/simulation/state", response_model=SimulationState, tags=["Simulation"])
def get_simulation_state() -> SimulationState:
    """Retrieve the current SimulationState."""
    return simulation_service.get_state()


# --- Metrics Endpoints ---


@router.post("/metrics/compare", response_model=BaselineVsOptimisedResponse, tags=["Metrics"])
def compare_baseline_vs_optimised(
    request: BaselineVsOptimisedRequest,
) -> BaselineVsOptimisedResponse:
    """Compare baseline vs optimised containment using identical initial conditions & seed."""
    return metrics_service.compare_baseline_vs_optimised(request)


# --- Phase 2: Dataset Intelligence, Spatial-Temporal & Scenario Endpoints ---

from pathlib import Path
from app.schemas.contracts import (
    DataQualityReport,
    DatasetDetailResponse,
    DatasetSummary,
    FireEventSummary,
    FirefightingUnitRecord,
    ScenarioContext,
    ScenarioInitFromDatasetRequest,
    StaticTerrainGrids,
    WeatherStepRecord,
    WeatherTimelineResponse,
)


@router.get("/datasets", response_model=List[DatasetSummary], tags=["Datasets"])
def list_datasets() -> List[DatasetSummary]:
    """List all registered datasets."""
    return dataset_service.list_datasets()


@router.post("/datasets/register-directory", response_model=DatasetDetailResponse, tags=["Datasets"])
def register_dataset_directory(directory_path: str, name: str | None = None) -> DatasetDetailResponse:
    """Register a local multi-file dataset directory (CSV, JSON, NPZ)."""
    return dataset_service.register_directory(Path(directory_path), name=name)


@router.get("/datasets/{dataset_id}", response_model=DatasetDetailResponse, tags=["Datasets"])
def get_dataset_detail(dataset_id: str) -> DatasetDetailResponse:
    """Get dataset metadata, schemas, NPZ keys, and quality report."""
    return dataset_service.get_dataset_detail(dataset_id)


@router.get("/datasets/{dataset_id}/quality", response_model=DataQualityReport, tags=["Datasets"])
def get_dataset_quality(dataset_id: str) -> DataQualityReport:
    """Get structured data-quality report for a dataset."""
    return dataset_service.get_quality_report(dataset_id)


@router.get("/datasets/{dataset_id}/scenarios", response_model=List[str], tags=["Datasets"])
def list_dataset_scenarios(dataset_id: str) -> List[str]:
    """List available weather scenarios in a dataset."""
    return dataset_service.list_scenarios(dataset_id)


@router.get("/datasets/{dataset_id}/events", response_model=List[FireEventSummary], tags=["Datasets"])
def list_dataset_events(dataset_id: str) -> List[FireEventSummary]:
    """List available fire events in a dataset."""
    return dataset_service.list_fire_events(dataset_id)


@router.get("/datasets/{dataset_id}/terrain", response_model=StaticTerrainGrids, tags=["Datasets"])
def get_dataset_terrain(dataset_id: str) -> StaticTerrainGrids:
    """Convert static_layers into aligned 64x64 terrain grids."""
    return dataset_service.get_terrain_grids(dataset_id)


@router.get(
    "/datasets/{dataset_id}/scenarios/{scenario_id}/weather",
    response_model=WeatherTimelineResponse,
    tags=["Datasets"],
)
def get_weather_timeline(dataset_id: str, scenario_id: str) -> WeatherTimelineResponse:
    """Retrieve full 10-minute weather timeline for a scenario."""
    timeline = dataset_service.get_weather_timeline(dataset_id, scenario_id)
    return WeatherTimelineResponse(
        dataset_id=dataset_id,
        scenario_id=scenario_id,
        step_duration_minutes=settings.step_duration_minutes,
        total_steps=len(timeline),
        timeline=timeline,
    )


@router.get(
    "/datasets/{dataset_id}/scenarios/{scenario_id}/weather/{step}",
    response_model=WeatherStepRecord,
    tags=["Datasets"],
)
def get_weather_at_step(dataset_id: str, scenario_id: str, step: int) -> WeatherStepRecord:
    """Retrieve weather at a specific 10-minute simulation step."""
    timeline = dataset_service.get_weather_timeline(dataset_id, scenario_id)
    return dataset_service.temporal_service.get_weather_at_step(timeline, step)


@router.get(
    "/datasets/{dataset_id}/resources",
    response_model=List[FirefightingUnitRecord],
    tags=["Datasets"],
)
def list_dataset_resources(dataset_id: str) -> List[FirefightingUnitRecord]:
    """List available firefighting resources in a dataset."""
    return dataset_service.list_firefighting_units(dataset_id)


@router.post("/scenarios/initialize", response_model=ScenarioContext, tags=["Scenarios"])
def initialize_scenario_context(request: ScenarioInitFromDatasetRequest) -> ScenarioContext:
    """Build a unified ScenarioContext from a registered dataset."""
    return dataset_service.build_scenario_context(
        dataset_id=request.dataset_id,
        scenario_id=request.scenario_id,
        event_id=request.event_id,
        random_seed=request.random_seed,
    )


# --- Phase 1 Real-Time Engine: Strategy Switch & WebSocket Delta Stream ---

from fastapi import WebSocket, WebSocketDisconnect
import numpy as np


@router.post("/simulation/strategy", tags=["Simulation"])
def set_simulation_strategy(strategy: str) -> Dict[str, str]:
    """Switch active dispatch strategy ('none', 'baseline', 'optimised', 'hybrid')."""
    from app.api.dependencies import simulation_adapter
    simulation_adapter._strategy = strategy
    return {"strategy": strategy}


@router.websocket("/ws/simulation")
async def simulation_websocket(websocket: WebSocket) -> None:
    """Stream simulation state and changed-cell deltas over WebSocket."""
    await websocket.accept()
    prev_grid: np.ndarray | None = None
    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action", "step")
            if action == "step":
                steps = int(msg.get("steps", 1))
                state = simulation_service.step(steps=steps)
                curr = np.asarray(state.fire_grid, dtype=int)
                deltas = []
                if prev_grid is not None:
                    changed = np.argwhere(curr != prev_grid)
                    deltas = [[int(r), int(c), int(curr[r, c])] for r, c in changed]
                prev_grid = curr
                await websocket.send_json({
                    "simulation_step": state.simulation_step,
                    "elapsed_minutes": state.metrics.elapsed_minutes,
                    "metrics": state.metrics.model_dump(),
                    "agents": [a.model_dump() for a in state.agents],
                    "deltas": deltas,
                    "fire_grid": state.fire_grid if not deltas else None,
                })
            elif action == "reset":
                state = simulation_service.reset()
                prev_grid = np.asarray(state.fire_grid, dtype=int)
                await websocket.send_json({
                    "simulation_step": state.simulation_step,
                    "elapsed_minutes": state.metrics.elapsed_minutes,
                    "metrics": state.metrics.model_dump(),
                    "agents": [a.model_dump() for a in state.agents],
                    "fire_grid": state.fire_grid,
                    "deltas": [],
                })
    except WebSocketDisconnect:
        pass


_ORGANIZER_SESSION: Dict[str, Any] = {}


@router.post("/organizer/pipeline", tags=["Organizer"])
def run_organizer_e2e_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    """End-to-end organizer pipeline: terrain -> causal fire & weather -> forecast -> regional intel -> containment step."""
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from app.services.organizer_containment_service import OrganizerResource, step_organizer_containment
    from app.services.organizer_dataset_service import load_organizer_resources, load_organizer_terrain
    from app.services.organizer_regional_intelligence import build_organizer_regional_intelligence
    from app.services.organizer_simulation_service import run_organizer_forecast
    from app.services.sensor_fusion_service import reconstruct_fire_state
    from app.services.weather_reconstruction_service import reconstruct_weather_fields

    scenario_id = str(payload.get("scenario_id", "CAL01"))
    cutoff_step = int(payload.get("cutoff_step", 18))
    strategy = str(payload.get("strategy", "nearest_greedy"))
    mode = str(payload.get("mode", "physics_only"))
    root = Path(__file__).resolve().parents[3] / "organizer_dataset"

    terr = load_organizer_terrain(root / "core_reference" / "terrain.csv")
    raw_res = load_organizer_resources(root / "core_reference" / "resources.csv")
    tp_df = pd.read_csv(root / "thermal_packets.csv")
    wp_df = pd.read_csv(root / "weather_packets.csv")

    recon = reconstruct_fire_state(tp_df, scenario_id, cutoff_step, method="latest", threshold=0.5, window_steps=6)
    w_res = reconstruct_weather_fields(wp_df, scenario_id, cutoff_step, spatial_method="idw")
    fc = run_organizer_forecast(
        recon["burning_grid"], terr["elevation_grid"], terr["vegetation_grid"], terr["moisture_grid"],
        w_res["wind_u_grid"], w_res["wind_v_grid"], mode=mode, agg_method="noisy_or", n_runs=3, base_seed=42, horizon_steps=6,
    )
    intel = build_organizer_regional_intelligence(recon, fc, terr["vegetation_grid"], terr["moisture_grid"])
    unit_scores = {u["unit_id"]: u["threat_score"] for u in intel["ranked_units"]}

    resources = [
        OrganizerResource(
            unit_id=r["unit_id"], row=r["row"], col=r["col"],
            speed_cells_per_step=r["speed_cells_per_step"],
            remaining_capacity_cells=r["capacity_cells"], max_capacity_cells=r["capacity_cells"],
            cooldown_steps=r["cooldown_steps"],
        )
        for r in raw_res
    ]
    fg_init = np.asarray(recon["burning_grid"], dtype=int)
    elev = np.asarray(terr["elevation_grid"], dtype=float)
    fuel = np.asarray(terr["vegetation_grid"], dtype=float)
    moist = np.asarray(terr["moisture_grid"], dtype=float)
    wu = np.asarray(w_res["wind_u_grid"], dtype=float)
    wv = np.asarray(w_res["wind_v_grid"], dtype=float)

    from copy import deepcopy
    fg_next = step_organizer_containment(
        deepcopy(resources), fg_init, elev, fuel, moist, wu, wv,
        np.random.default_rng(42), unit_scores, strategy=strategy, mode=mode,
    )
    _ORGANIZER_SESSION.clear()
    _ORGANIZER_SESSION.update({
        "scenario_id": scenario_id,
        "reconstruction": recon,
        "step": 0,
        "strategy": strategy,
        "mode": mode,
        "fire_grid": fg_init,
        "elevation_grid": elev,
        "fuel_grid": fuel,
        "moisture_grid": moist,
        "wind_u_grid": wu,
        "wind_v_grid": wv,
        "unit_scores": unit_scores,
        "resources": resources,
        "rng": np.random.default_rng(42),
    })
    return {
        "scenario_id": scenario_id,
        "cutoff_step": cutoff_step,
        "strategy": strategy,
        "mode": mode,
        "observation_coverage": recon["observation_coverage"],
        "estimated_burning_cells": recon["estimated_burning_cells"],
        "fire_grid": fg_init.tolist(),
        "forecast": fc,
        "regional_intelligence": intel,
        "resources": [{"unit_id": r.unit_id, "status": r.status, "row": r.row, "col": r.col, "remaining_capacity_cells": r.remaining_capacity_cells} for r in resources],
        "next_burning_cells": int((fg_next == 1).sum()),
    }


@router.post("/organizer/step", tags=["Organizer"])
def step_organizer_session(payload: Dict[str, Any] = None) -> Dict[str, Any]:
    """Advance the active organizer simulation session by one 10-minute step."""
    import numpy as np
    from app.services.organizer_containment_service import step_organizer_containment
    from app.services.organizer_regional_intelligence import build_organizer_regional_intelligence
    from app.services.organizer_simulation_service import run_organizer_forecast

    if not _ORGANIZER_SESSION or "fire_grid" not in _ORGANIZER_SESSION:
        raise HTTPException(status_code=400, detail="No active organizer session. Call POST /organizer/pipeline first.")
    payload = payload or {}
    strategy = str(payload.get("strategy", _ORGANIZER_SESSION["strategy"]))
    mode = str(payload.get("mode", _ORGANIZER_SESSION["mode"]))
    _ORGANIZER_SESSION["strategy"] = strategy
    _ORGANIZER_SESSION["mode"] = mode

    fg = step_organizer_containment(
        _ORGANIZER_SESSION["resources"],
        _ORGANIZER_SESSION["fire_grid"],
        _ORGANIZER_SESSION["elevation_grid"],
        _ORGANIZER_SESSION["fuel_grid"],
        _ORGANIZER_SESSION["moisture_grid"],
        _ORGANIZER_SESSION["wind_u_grid"],
        _ORGANIZER_SESSION["wind_v_grid"],
        _ORGANIZER_SESSION["rng"],
        _ORGANIZER_SESSION["unit_scores"],
        strategy=strategy,
        mode=mode,
    )
    _ORGANIZER_SESSION["fire_grid"] = fg
    _ORGANIZER_SESSION["step"] += 1

    fc = run_organizer_forecast(
        fg, _ORGANIZER_SESSION["elevation_grid"], _ORGANIZER_SESSION["fuel_grid"],
        _ORGANIZER_SESSION["moisture_grid"], _ORGANIZER_SESSION["wind_u_grid"],
        _ORGANIZER_SESSION["wind_v_grid"], mode=mode, agg_method="noisy_or",
        n_runs=3, base_seed=42 + _ORGANIZER_SESSION["step"], horizon_steps=6,
    )
    recon_stub = {
        "scenario_id": _ORGANIZER_SESSION["scenario_id"],
        "cutoff_step": _ORGANIZER_SESSION["step"],
        "burning_grid": fg.tolist(),
        "estimated_burning_cells": int((fg == 1).sum()),
        "observation_coverage": 1.0,
        "units_summary": [
            {
                "unit_id": f"U{idx}",
                "estimated_burning_cells": int((fg[(idx - 1) // 4 * 16 : ((idx - 1) // 4 + 1) * 16, (idx - 1) % 4 * 16 : ((idx - 1) % 4 + 1) * 16] == 1).sum()),
                "observed_cells": 256,
                "observation_coverage": 1.0,
            }
            for idx in range(1, 17)
        ],
    }
    original = _ORGANIZER_SESSION["reconstruction"]
    recon_stub["cutoff_step"] += original["cutoff_step"]
    recon_stub["observation_coverage"] = original["observation_coverage"]
    for unit, observed in zip(recon_stub["units_summary"], original["units_summary"]):
        for field in ("observed_cells", "observation_coverage"):
            unit[field] = observed[field]
    intel = build_organizer_regional_intelligence(
        recon_stub, fc, _ORGANIZER_SESSION["fuel_grid"], _ORGANIZER_SESSION["moisture_grid"]
    )
    _ORGANIZER_SESSION["unit_scores"] = {u["unit_id"]: u["threat_score"] for u in intel["ranked_units"]}
    active_cells = int((fg == 1).sum())
    burned_ha = float(((fg == 1) | (fg == 2)).sum())
    return {
        "scenario_id": _ORGANIZER_SESSION["scenario_id"],
        "step": _ORGANIZER_SESSION["step"],
        "strategy": strategy,
        "mode": mode,
        "active_fire_cells": active_cells,
        "burned_area_ha": burned_ha,
        "fire_grid": fg.tolist(),
        "regional_intelligence": intel,
        "resources": [
            {
                "unit_id": r.unit_id,
                "status": r.status,
                "row": r.row,
                "col": r.col,
                "remaining_capacity_cells": r.remaining_capacity_cells,
                "suppressed_cells": r.suppressed_cells,
                "distance_travelled_cells": round(r.distance_travelled_cells, 2),
            }
            for r in _ORGANIZER_SESSION["resources"]
        ],
    }


@router.get("/datasets/{dataset_id}/compatibility", tags=["Datasets"])
def get_dataset_compatibility(dataset_id: str) -> Dict[str, Any]:
    """Return attribute-driven capability compatibility assessment for a registered dataset."""
    from app.services.attribute_compatibility_service import assess_attribute_compatibility

    rec = dataset_service._get_record(dataset_id)
    cols_by_file = {name: list(df.columns) for name, df in rec.raw_tables.items()}
    return assess_attribute_compatibility(cols_by_file)


@router.post("/datasets/{dataset_id}/adaptive-initialize", tags=["Datasets"])
def adaptive_initialize_dataset(dataset_id: str, payload: Dict[str, Any] = None) -> Dict[str, Any]:
    """Legacy inspection contract. Never populate missing cells with invented measurements."""
    rec = dataset_service._get_record(dataset_id)
    compat = get_dataset_compatibility(dataset_id)
    payload = payload or {}
    options = command.sources(rec)
    scenario = payload.get("scenario_id", next(iter(options), None))
    if not options.get(scenario):
        raise HTTPException(422, "Choose a listed scenario and checkpoint.")
    checkpoint = payload.get("cutoff_step", options[scenario][0])
    args = dict(scenario=scenario, checkpoint=checkpoint)
    try:
        preview = command.run(rec, args)
    except ValueError as exc:
        # Sparse samples can be inspected without inferring a complete landscape.
        samples = next((t for t in rec.raw_tables.values() if {"row","col","fuel_density"} <= set(t)
                        and {"elevation","elevation_m"} & set(t)), None)
        if samples is None:
            return dict(status="insufficient",dataset_id=dataset_id,missing_essential=[str(exc)],
                        missing_optional=[],compatibility=compat)
        missing = [dict(attribute=k,reason="Unavailable in this sample") for k in ("moisture","wind_u","wind_v","initial_fire")
                   if k not in samples]
        return dict(status="partial" if missing else "ready",dataset_id=dataset_id,
                    estimated_burning_cells=int((samples["initial_fire"]==1).sum()) if "initial_fire" in samples else None,
                    missing_optional=missing,missing_essential=[str(exc)],selected_model=None,
                    prediction_available=False,compatibility=compat)
    info = preview["info"]
    mode = payload.get("mode") or next(iter(info["modes"]), None)
    result = command_start(dataset_id,dict(args,mode=mode)) if mode else preview
    return dict(status="insufficient" if not mode else "partial" if info["missing"] else "ready",
                dataset_id=dataset_id,dataset_name=rec.name,selected_model=mode,session=result.get("session"),
                prediction_available=bool(mode),missing_essential=[] if mode else info["notes"],
                missing_optional=[dict(attribute=k,reason="Missing predictive input") for k in info["missing"]],
                compatibility=compat,terrain=preview["layers"],fire_grid=result["fire"],
                estimated_burning_cells=int((np.asarray(result["fire"])==1).sum()) if result["fire"] is not None else None,
                resources=result["resources"],regional_intelligence=dict(ranked_units=result["regions"],forecast_mode=mode))


@router.post("/ml/predict/adaptive-propagation", tags=["ML"])
def predict_adaptive_propagation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Unified intelligent propagation prediction supporting complete, extra, and incomplete features."""
    from app.services.unified_propagation_service import UnifiedPropagationService

    svc = UnifiedPropagationService()
    return svc.predict(payload)

from app.services import command
from app.config import BASE_DIR
from functools import lru_cache


@lru_cache(maxsize=3)
def _reference(name):
    path = BASE_DIR.parent / name
    return dataset_service.register_directory(path, name=name).dataset_id


@router.get("/command/reference/{name}")
def reference(name: str):
    if name not in ("organizer_dataset", "Fireline_Training_Dataset_v2", "FIRELINE_Mountain_Test"):
        raise HTTPException(404, "Unknown reference")
    return {"dataset_id": _reference(name)}


@router.get("/command/{dataset_id}")
def command_options(dataset_id: str):
    return command.sources(dataset_service._get_record(dataset_id))


@router.post("/command/{dataset_id}")
def command_start(dataset_id: str, payload: Dict[str, Any]):
    try:
        return command.run(dataset_service._get_record(dataset_id), payload)
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise HTTPException(422, f"Check dataset values and selection: {exc}") from exc


@router.post("/command/session/{session}/{step}")
def command_step(session: str, step: int, strategy: str):
    return command.advance(session,step,strategy)


@router.post("/command/session/{session}/{step}/strategy")
def update_command_strategy(session: str, step: int, strategy: str):
    return command.advance(session,step,strategy,replan=True)


@router.post("/command/{dataset_id}/compare")
def command_compare(dataset_id: str, payload: Dict[str, Any]):
    from app.services.command_benchmark import compare
    try:
        return compare(dataset_service._get_record(dataset_id), payload)
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise HTTPException(422, f"Cannot compare strategies: {exc}") from exc
