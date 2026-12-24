import { Component, useEffect, useRef, useState, type ReactNode } from "react";
import {
  Activity,
  BarChart3,
  Database,
  Flame,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Shield,
  StepForward,
  Truck,
} from "lucide-react";
import { firelineApi } from "./api/client";
import { GridCanvas } from "./components/GridCanvas";
import { QualityAndMetricsPanel } from "./components/QualityAndMetricsPanel";
import { RegionalIntelligencePanel, type RegionalIntelligenceData } from "./components/RegionalIntelligencePanel";

import { StrategyComparison } from "./components/StrategyComparison";
import { Terrain3D, type CameraPreset, type QualityPreset, type VisualTheme } from "./components/Terrain3D";
import { TopRiskTable } from "./components/TopRiskTable";
import demoRecording from "./data/demo_e040_s2_seed104.json";
import type {
  DatasetDetail,
  FireEventSummary,
  FirefightingUnit,
  HealthResponse,
  MapLayer,
  MLPredictionResponse,
  ScenarioContext,
} from "./types/fireline";

type NavSection = "overview" | "predictive" | "resources" | "comparison" | "validation";

interface SimHistoryPoint {
  step: number;
  burned: number;
  active: number;
  travel: number;
}

interface MissionEventRow {
  time: string;
  type: "Critical" | "Operations" | "Information";
  unit: string;
  desc: string;
}

function Sparkline({ data, color }: { data: number[]; color: string }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (data.length < 2) {
    return <div className="muted">Waiting for simulation steps...</div>;
  }
  const w = 220;
  const h = 44;
  const max = Math.max(...data, 1);
  const pts = data
    .map((v, i) => `${(i / (data.length - 1)) * w},${h - (v / max) * (h - 6) - 3}`)
    .join(" ");
  return (
    <div style={{ position: "relative" }}>
      <svg
        width="100%"
        height={h}
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="none"
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          setHoverIdx(Math.round(ratio * (data.length - 1)));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <polyline fill="none" stroke={color} strokeWidth="2" points={pts} />
        {hoverIdx !== null && (
          <circle
            cx={(hoverIdx / (data.length - 1)) * w}
            cy={h - (data[hoverIdx] / max) * (h - 6) - 3}
            r="3.5"
            fill={color}
          />
        )}
      </svg>
      {hoverIdx !== null && (
        <div className="muted" style={{ fontSize: "0.7rem", marginTop: 2 }}>
          Step {hoverIdx} ({hoverIdx * 10}m): {data[hoverIdx]}
        </div>
      )}
    </div>
  );
}

class DashboardErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean; message: string }> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || "Unexpected rendering error" };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="error-banner" style={{ margin: 16 }}>
          Dashboard Error: {this.state.message}{" "}
          <button className="btn-sm" onClick={() => this.setState({ hasError: false, message: "" })}>
            Recover
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function AppInner() {
  const [section, setSection] = useState<NavSection>(location.hash === "#comparison" ? "comparison" : "overview");
  const [viewMode, setViewMode] = useState<"3d" | "2d">("3d");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetDetail | null>(null);
  const [events, setEvents] = useState<FireEventSummary[]>([]);
  const [selectedScenario, setSelectedScenario] = useState<string>("");
  const [selectedEvent, setSelectedEvent] = useState<string>("");
  const [seed, setSeed] = useState<number>(104);
  const [strategy, setStrategy] = useState<string>("hybrid");
  const [speedMs, setSpeedMs] = useState<number>(600);
  const [visualTheme, setVisualTheme] = useState<VisualTheme>("realistic");
  const [quality] = useState<QualityPreset>("medium");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("overview");
  const [resetSignal, setResetSignal] = useState<number>(0);
  const [context, setContext] = useState<ScenarioContext | null>(null);
  const [activeLayer, setActiveLayer] = useState<MapLayer>("vegetation");
  const [mlMaps, setMlMaps] = useState<{
    ignition: MLPredictionResponse | null;
    propagation: MLPredictionResponse | null;
    vulnerability: MLPredictionResponse | null;
  }>({ ignition: null, propagation: null, vulnerability: null });
  const [error, setError] = useState<string | null>(null);
  const [simRunning, setSimRunning] = useState<boolean>(false);
  const [simStep, setSimStep] = useState<number>(0);
  const [simMetrics, setSimMetrics] = useState<Record<string, number> | null>(null);
  const [liveFireGrid, setLiveFireGrid] = useState<number[][] | null>(null);
  const [liveUnits, setLiveUnits] = useState<FirefightingUnit[] | null>(null);
  const [isDemoMode, setIsDemoMode] = useState<boolean>(true);
  const [history, setHistory] = useState<SimHistoryPoint[]>(demoRecording.history);
  const [eventRows, setEventRows] = useState<MissionEventRow[]>([]);
  const [eventFilter, setEventFilter] = useState<string>("All");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [cmdOpen, setCmdOpen] = useState<boolean>(false);
  const [cmdQuery, setCmdQuery] = useState<string>("");
  const [fullScreenSim, setFullScreenSim] = useState<boolean>(false);
  const [opMode, setOpMode] = useState<"ignition" | "forecast" | "containment">("containment");
  const [selectedCell, setSelectedCell] = useState<{ r: number; c: number } | null>(null);
  const [selectedGeoUnit, setSelectedGeoUnit] = useState<string | null>(null);
  const [geoFocusSignal, setGeoFocusSignal] = useState<number>(0);
  const [showBoundaries, setShowBoundaries] = useState<boolean>(true);
  const [regionalIntel, setRegionalIntel] = useState<RegionalIntelligenceData | null>(null);
  const [showNetworkOverlay, setShowNetworkOverlay] = useState(true);
  const [ignitionMode, setIgnitionMode] = useState<"dataset" | "ai" | "manual">("dataset");
  const [riskScale, setRiskScale] = useState<number>(0.02);
  const [manualCells, setManualCells] = useState<Array<{ row: number; col: number }>>([]);
  const [ignitionStatusMsg, setIgnitionStatusMsg] = useState<string | null>(null);
  const [xaiExplanation, setXaiExplanation] = useState<any | null>(null);

  useEffect(() => {
    firelineApi
      .getRegionalIntelligence(60)
      .then((res) => setRegionalIntel(res))
      .catch(() => {});
  }, [simStep]);
  const [whatIfTemp, setWhatIfTemp] = useState<number>(30);
  const [whatIfHumidity, setWhatIfHumidity] = useState<number>(30);
  const [whatIfWind, setWhatIfWind] = useState<number>(5);
  const [whatIfProb, setWhatIfProb] = useState<number | null>(null);
  const [forecastSteps, setForecastSteps] = useState<number>(18);
  const [forecastFrames, setForecastFrames] = useState<Array<{ step: number; grid: number[][]; burned: number; active: number }>>([]);
  const [forecastIdx, setForecastIdx] = useState<number>(0);
  const stepInFlightRef = useRef<boolean>(false);

  useEffect(() => {
    async function bootstrap() {
      try {
        const h = await firelineApi.getHealth();
        setHealth(h);
        const ds = await firelineApi.trainingDataset();
        setDataset(ds);
        const [scens, evts] = await Promise.all([
          firelineApi.listScenarios(ds.dataset_id),
          firelineApi.listEvents(ds.dataset_id),
        ]);
        setEvents(evts);
        const e040 = evts.find((e) => e.event_id === "E040") || evts[0];
        if (e040) {
          setSelectedEvent(e040.event_id);
          setSelectedScenario(e040.scenario_id || scens[0] || "");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to connect to backend.");
      }
    }
    bootstrap();
  }, []);

  useEffect(() => {
    if (!dataset || !selectedScenario) return;
    async function loadScenario() {
      try {
        const ctx = await firelineApi.initializeScenario(
          dataset!.dataset_id,
          selectedScenario,
          selectedEvent || null
        );
        setContext(ctx);
        setLiveFireGrid(ctx.initial_fire_grid);
        setLiveUnits(ctx.available_units);
        setSimStep(0);
        setSimMetrics(null);
        setSimRunning(false);
        setIsDemoMode(true);
        setHistory(demoRecording.history);
        setEventRows([
          {
            time: "0 min",
            type: "Information",
            unit: selectedEvent || "Scenario",
            desc: `Loaded ${selectedEvent} (${selectedScenario})`,
          },
        ]);

        const sg = ctx.static_grids;
        const w = ctx.weather_timeline[0]?.weather;
        if (sg.elevation && sg.vegetation_density && sg.moisture && w) {
          const payload = {
            elevation_grid: sg.elevation,
            vegetation_grid: sg.vegetation_density,
            moisture_grid: sg.moisture,
            fire_grid: ctx.initial_fire_grid,
            asset_value_grid: sg.asset_values,
            weather: w,
          };
          const [ign, prop, vuln] = await Promise.all([
            firelineApi.predictRisk("ignition", payload),
            firelineApi.predictRisk("propagation", payload),
            firelineApi.predictRisk("vulnerability", payload),
          ]);
          setMlMaps({ ignition: ign, propagation: prop, vulnerability: vuln });
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load scenario.");
      }
    }
    loadScenario();
  }, [dataset, selectedScenario, selectedEvent]);

  const handleInitSim = async () => {
    if (!context) return;
    const sg = context.static_grids;
    const w = context.weather_timeline[0]?.weather;
    if (!sg.elevation || !sg.vegetation_density || !sg.moisture || !w) return;
    await firelineApi.setStrategy(strategy);
    const res = await firelineApi.initializeSimulation({
      random_seed: seed,
      fire_grid: context.initial_fire_grid,
      elevation_grid: sg.elevation,
      vegetation_grid: sg.vegetation_density,
      moisture_grid: sg.moisture,
      weather: w,
      agents: context.available_units.map((u) => ({
        agent_id: u.unit_id,
        agent_type: u.unit_type,
        row: u.row,
        col: u.col,
        status: u.status,
        capacity: 1.0,
        metadata: { speed_cells_per_step: 1.0, suppression_radius_cells: 1.0, cooldown_steps: 1 },
      })),
    });
    setLiveFireGrid(res.fire_grid);
    setIsDemoMode(false);
    setSimStep(res.simulation_step);
    setSimMetrics(res.metrics);
    setHistory([{ step: 0, burned: res.metrics.burned_area_ha, active: res.metrics.active_fire_cells, travel: 0 }]);
    setEventRows((prev) => [
      { time: "0 min", type: "Operations", unit: "Engine", desc: `Initialized seed=${seed}, strategy=${strategy}` },
      ...prev.slice(0, 24),
    ]);
  };

  const handleStepSim = async () => {
    if (stepInFlightRef.current) return;
    stepInFlightRef.current = true;
    try {
      setError(null);
      const res = await firelineApi.stepSimulation(1);
      setLiveFireGrid(res.fire_grid);
      setLiveUnits(
        (res as unknown as { agents?: Array<{ agent_id: string; agent_type: string; row: number; col: number; capacity: number; status: string }> }).agents?.map((a) => ({
          unit_id: a.agent_id,
          unit_type: a.agent_type,
          row: a.row,
          col: a.col,
          capacity: a.capacity,
          status: a.status,
        })) ?? liveUnits
      );
      setSimStep(res.simulation_step);
      setSimMetrics(res.metrics);
      setHistory((prev) => [
        ...prev,
        {
          step: res.simulation_step,
          burned: res.metrics.burned_area_ha,
          active: res.metrics.active_fire_cells,
          travel: Math.round((res.metrics.agent_travel_distance_cells ?? 0) * 100),
        },
      ]);
      setEventRows((prev) => [
        {
          time: `${res.simulation_step * 10} min`,
          type: res.metrics.active_fire_cells > 0 ? "Critical" : "Operations",
          unit: "Simulation",
          desc: `${res.metrics.burned_area_ha} ha burned • ${res.metrics.active_fire_cells} active cells`,
        },
        ...prev.slice(0, 24),
      ]);
    } catch (err) {
      setSimRunning(false);
      setError(err instanceof Error ? err.message : "Simulation step failed.");
    } finally {
      stepInFlightRef.current = false;
    }
  };

  const handleResetSim = async () => {
    setSimRunning(false);
    setError(null);
    const res = await firelineApi.resetSimulation();
    setLiveFireGrid(res.fire_grid);
    setLiveUnits(context?.available_units ?? null);
    setSimStep(res.simulation_step);
    setSimMetrics(res.metrics);
    setHistory([]);
  };

  useEffect(() => {
    if (!simRunning) return;
    const id = setInterval(() => {
      handleStepSim().catch(() => setSimRunning(false));
    }, speedMs);
    return () => clearInterval(id);
  }, [simRunning, speedMs]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((o) => !o);
        return;
      }
      if (e.key === "Escape") {
        setCmdOpen(false);
        setFullScreenSim(false);
        return;
      }
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        setSimRunning((r) => !r);
      } else if (e.key.toLowerCase() === "n") {
        handleStepSim().catch(() => {});
      } else if (e.key.toLowerCase() === "c") {
        setResetSignal((s) => s + 1);
      } else if (e.key.toLowerCase() === "m") {
        setViewMode((m) => (m === "3d" ? "2d" : "3d"));
      } else if (e.key.toLowerCase() === "f") {
        setFullScreenSim((f) => !f);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const unitsToShow = liveUnits ?? context?.available_units ?? [];
  const filteredEvents = eventRows.filter((ev) => {
    if (eventFilter !== "All" && ev.type !== eventFilter) return false;
    if (searchQuery && !`${ev.unit} ${ev.desc}`.toLowerCase().includes(searchQuery.toLowerCase())) return false;
    return true;
  });

  const riskGridFor3D =
    activeLayer === "ignition"
      ? mlMaps.ignition?.risk_grid ?? null
      : activeLayer === "vulnerability"
      ? mlMaps.vulnerability?.risk_grid ?? null
      : activeLayer === "propagation"
      ? mlMaps.propagation?.risk_grid ?? null
      : null;

  return (
    <div className="command-shell">
      <aside className="sidebar">
        <div className="brand-icon" title="FIRELINE">
          <Flame size={20} color="#f97316" />
        </div>
        <nav className="nav-list">
          <button className={section === "overview" ? "nav-btn active" : "nav-btn"} onClick={() => setSection("overview")} title="Command Overview">
            <Activity size={18} />
          </button>
          <button className={section === "predictive" ? "nav-btn active" : "nav-btn"} onClick={() => setSection("predictive")} title="Predictive Intelligence">
            <Layers size={18} />
          </button>
          <button className={section === "resources" ? "nav-btn active" : "nav-btn"} onClick={() => setSection("resources")} title="Resource Management">
            <Truck size={18} />
          </button>
          <button className={section === "comparison" ? "nav-btn active" : "nav-btn"} onClick={() => setSection("comparison")} title="Strategy Comparison">
            <BarChart3 size={18} />
          </button>
          <button className={section === "validation" ? "nav-btn active" : "nav-btn"} onClick={() => setSection("validation")} title="Data & Model Validation">
            <Database size={18} />
          </button>
        </nav>
        <div className="sidebar-footer">
          <span className={`dot ${health ? "dot-ok" : "dot-err"}`} title="Backend API" />
          <span className={`dot ${health?.engines.ml.available ? "dot-ok" : "dot-err"}`} title="ML Engine" />
          <span className={`dot ${health?.engines.simulation.available ? "dot-ok" : "dot-err"}`} title="Simulation Engine" />
        </div>
      </aside>

      <div className="main-area">
        <header className="top-nav">
          <div className="breadcrumb">
            <span>FIRELINE</span> &gt; <strong>{section === "overview" ? "Command Overview" : section}</strong>
          </div>
          <div className="top-nav-right">
            <input
              type="text"
              className="search-input"
              placeholder="Filter events / units..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <span className="status-pill" style={{ color: isDemoMode ? "#ffb547" : "#2dd4a0" }}>
              {isDemoMode ? "Demo Preview — Synthetic Simulation" : "Live Simulation"}
            </span>
            <a href="/" className="btn-sm">Command overview &amp; uploads</a>
            <button className="btn-launch" onClick={handleInitSim}>
              Launch Simulation
            </button>
          </div>
        </header>

        <div className="dashboard-content">
          <div className="compact-toolbar" style={{ marginBottom: 0 }}>
            <button
              className={opMode === "ignition" ? "btn-sm btn-accent" : "btn-sm"}
              onClick={() => { setOpMode("ignition"); setSection("overview"); setActiveLayer("ignition"); }}
            >
              Mode 1: Ignition Intelligence
            </button>
            <button
              className={opMode === "forecast" ? "btn-sm btn-accent" : "btn-sm"}
              onClick={() => { setOpMode("forecast"); setSection("overview"); setActiveLayer("propagation"); }}
            >
              Mode 2: Wildfire Forecasting
            </button>
            <button
              className={opMode === "containment" ? "btn-sm btn-accent" : "btn-sm"}
              onClick={() => { setOpMode("containment"); setSection("overview"); setActiveLayer("vegetation"); }}
            >
              Mode 3: Intelligent Containment
            </button>
          </div>
          {error && <div className="error-banner">Error: {error}</div>}

          {section === "overview" && (
            <>
              <div className="kpi-grid-5">
                <div className="kpi-card" style={{ cursor: "pointer" }} onClick={() => setCameraPreset("fire")} title="Click to focus camera on active wildfire">
                  <div className="kpi-top"><span>Active Wildfire</span><Flame size={14} color="#f43f5e" /></div>
                  <div className="kpi-val">
                    {Array.isArray(regionalIntel?.currently_ignited)
                      ? `${regionalIntel.currently_ignited.reduce((s, u) => s + (u.active_burning_cells ?? 0), 0)} cells`
                      : simMetrics
                      ? `${simMetrics.active_fire_cells} cells`
                      : `${history[history.length - 1]?.active ?? 0} cells`}
                  </div>
                  <div className="kpi-sub">Step {simStep} ({simStep * 10} min)</div>
                </div>
                <div className="kpi-card" style={{ cursor: "pointer" }} onClick={() => setSection("comparison")} title="Click to open Strategy Comparison">
                  <div className="kpi-top"><span>Burned Area</span><Activity size={14} color="#f97316" /></div>
                  <div className="kpi-val">{simMetrics ? `${simMetrics.burned_area_ha} ha` : `${history[history.length - 1]?.burned ?? 0} ha`}</div>
                  <div className="kpi-sub">100 m × 100 m resolution</div>
                </div>
                <div className="kpi-card" style={{ cursor: "pointer" }} onClick={() => setCameraPreset("overview")} title="Click to reset to Strategic Overview">
                  <div className="kpi-top"><span>Containment</span><Shield size={14} color="#10b981" /></div>
                  <div className="kpi-val">{simMetrics?.containment_time_minutes ? `${simMetrics.containment_time_minutes} min` : simMetrics ? "Active" : "Demo"}</div>
                  <div className="kpi-sub">Rate: {simMetrics ? `${Math.round((simMetrics.containment_rate ?? 0) * 100)}%` : "—"}</div>
                </div>
                <div className="kpi-card" style={{ cursor: "pointer" }} onClick={() => setSection("resources")} title="Click to open Resource Management">
                  <div className="kpi-top"><span>Firefighting Units</span><Truck size={14} color="#22d3ee" /></div>
                  <div className="kpi-val">{unitsToShow.length} units</div>
                  <div className="kpi-sub">Travel: {Math.round((simMetrics?.agent_travel_distance_cells ?? 0) * 100)} m</div>
                </div>
                <div className="kpi-card" style={{ cursor: "pointer" }} onClick={() => setSection("predictive")} title="Click to open Predictive Intelligence">
                  <div className="kpi-top"><span>Asset Exposure</span><Layers size={14} color="#fbbf24" /></div>
                  <div className="kpi-val">{context ? "Monitored" : "—"}</div>
                  <div className="kpi-sub">Strategy: {strategy}</div>
                </div>
              </div>

              <div className="center-row">
                <div className="panel-card">
                  <div className="panel-header">
                    <h2>Live Wildfire Operations</h2>
                    <div className="compact-toolbar">
                      <select
                        value={selectedEvent}
                        onChange={(e) => {
                          const eid = e.target.value;
                          setSelectedEvent(eid);
                          const found = events.find((ev) => ev.event_id === eid);
                          if (found?.scenario_id) setSelectedScenario(found.scenario_id);
                        }}
                      >
                        {events.map((ev) => (
                          <option key={ev.event_id} value={ev.event_id}>{ev.event_id} ({ev.scenario_id})</option>
                        ))}
                      </select>
                      <select value={strategy} onChange={(e) => { setStrategy(e.target.value); firelineApi.setStrategy(e.target.value).catch(() => {}); }}>
                        <option value="hybrid">Hybrid</option>
                        <option value="baseline">Baseline</option>
                        <option value="optimised">Predictive</option>
                        <option value="regional_priority">Regional Priority (Exp.)</option>
                        <option value="none">None</option>
                      </select>
                      <select value={activeLayer} onChange={(e) => setActiveLayer(e.target.value as MapLayer)}>
                        <option value="vegetation">Terrain &amp; Veg</option>
                        <option value="propagation">Propagation Risk</option>
                        <option value="ignition">Ignition Risk</option>
                        <option value="vulnerability">Vulnerability</option>
                      </select>
                      <select value={visualTheme} onChange={(e) => setVisualTheme(e.target.value as VisualTheme)}>
                        <option value="realistic">Realistic</option>
                        <option value="scientific">Scientific</option>
                        <option value="intelligence">Intelligence</option>
                      </select>
                      <select value={cameraPreset} onChange={(e) => setCameraPreset(e.target.value as CameraPreset)}>
                        <option value="overview">Overview</option>
                        <option value="drone">Drone</option>
                        <option value="ground">Ground</option>
                        <option value="fire">Fire Close-Up</option>
                        <option value="topdown">Top-Down</option>
                      </select>
                      <select
                        value={ignitionMode}
                        onChange={(e) => {
                          setIgnitionMode(e.target.value as "dataset" | "ai" | "manual");
                          setIgnitionStatusMsg(null);
                        }}
                        title="Ignition Initialization Mode"
                      >
                        <option value="dataset">Dataset-Based Ignition</option>
                        <option value="ai">AI-Driven Ignition (Exp.)</option>
                        <option value="manual">Manual Ignition</option>
                      </select>
                      <select
                        value={selectedGeoUnit ?? ""}
                        onChange={(e) => {
                          setSelectedGeoUnit(e.target.value || null);
                          setSelectedCell(null);
                        }}
                      >
                        <option value="">Forest Overview (U1–U16)</option>
                        {Array.from({ length: 16 }, (_, i) => `U${i + 1}`).map((u) => (
                          <option key={u} value={u}>Region {u} (256 ha)</option>
                        ))}
                      </select>
                      {ignitionMode === "ai" && (
                        <>
                          <span className="badge badge-amber" title="Experimental Risk-Informed Ignition Simulation">Exp. AI Ignition</span>
                          <input
                            type="number"
                            step="0.01"
                            min="0"
                            max="1"
                            value={riskScale}
                            onChange={(e) => setRiskScale(Number(e.target.value))}
                            style={{ width: 58 }}
                            title="Experimental Risk Scale"
                          />
                          <button
                            className="btn-sm btn-accent"
                            disabled={!context || !mlMaps.ignition}
                            onClick={async () => {
                              if (!context || !mlMaps.ignition) return;
                              setIgnitionStatusMsg("Running AI-driven ignition...");
                              try {
                                const res = await firelineApi.runAiIgnition({
                                  ignition_risk_grid: mlMaps.ignition.risk_grid,
                                  vegetation_grid: context.static_grids.vegetation_density ?? [],
                                  seed,
                                  risk_scale: riskScale,
                                });
                                if (res.ignited_count === 0) {
                                  setLiveFireGrid(res.fire_grid);
                                  setIgnitionStatusMsg("0 ignitions triggered (unignited forest preserved).");
                                } else {
                                  const initRes = await firelineApi.initializeSimulation({
                                    random_seed: seed,
                                    fire_grid: res.fire_grid,
                                    elevation_grid: context.static_grids.elevation ?? [],
                                    vegetation_grid: context.static_grids.vegetation_density ?? [],
                                    moisture_grid: context.static_grids.moisture ?? [],
                                    weather: context.weather_timeline[0]?.weather ?? { temperature_c: 25, humidity_pct: 40, wind_speed_mps: 5, wind_direction_deg: 180, precipitation_mm: 0 },
                                    agents: [],
                                  });
                                  setLiveFireGrid(initRes.fire_grid);
                                  setSimStep(0);
                                  setIgnitionStatusMsg(`AI-driven ignition: ${res.ignited_count} cell(s) ignited.`);
                                }
                              } catch (err: any) {
                                setIgnitionStatusMsg(`AI ignition error: ${err?.message ?? err}`);
                              }
                            }}
                          >
                            Simulate AI Ignition
                          </button>
                        </>
                      )}
                      {ignitionMode === "manual" && (
                        <>
                          <span className="muted">{manualCells.length} cell(s)</span>
                          <button
                            className="btn-sm btn-accent"
                            disabled={!context || manualCells.length === 0}
                            onClick={async () => {
                              if (!context) return;
                              try {
                                const res = await firelineApi.runManualIgnition({
                                  cells: manualCells,
                                  vegetation_grid: context.static_grids.vegetation_density ?? [],
                                });
                                const initRes = await firelineApi.initializeSimulation({
                                  random_seed: seed,
                                  fire_grid: res.fire_grid,
                                  elevation_grid: context.static_grids.elevation ?? [],
                                  vegetation_grid: context.static_grids.vegetation_density ?? [],
                                  moisture_grid: context.static_grids.moisture ?? [],
                                  weather: context.weather_timeline[0]?.weather ?? { temperature_c: 25, humidity_pct: 40, wind_speed_mps: 5, wind_direction_deg: 180, precipitation_mm: 0 },
                                  agents: [],
                                });
                                setLiveFireGrid(initRes.fire_grid);
                                setSimStep(0);
                                setIgnitionStatusMsg(`Manual ignition: ${res.ignited_count} cell(s) ignited.`);
                              } catch (err: any) {
                                setIgnitionStatusMsg(`Manual ignition error: ${err?.message ?? err}`);
                              }
                            }}
                          >
                            Ignite Selected
                          </button>
                          {manualCells.length > 0 && (
                            <button className="btn-sm" onClick={() => setManualCells([])}>Clear</button>
                          )}
                        </>
                      )}
                      {ignitionStatusMsg && <span className="muted" style={{ fontSize: "0.75rem" }}>{ignitionStatusMsg}</span>}
                      <button className="btn-sm" onClick={() => setShowBoundaries((b) => !b)}>
                        {showBoundaries ? "Hide U1–U16" : "Show U1–U16"}
                      </button>
                      <input type="number" className="seed-input" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
                    </div>
                  </div>

                  <div className="compact-toolbar">
                    <button className="btn-sm btn-accent" onClick={handleInitSim}>Init</button>
                    <button
                      className="btn-sm"
                      onClick={async () => {
                        if (!simRunning && !simMetrics) {
                          await handleInitSim();
                        }
                        setSimRunning((r) => !r);
                      }}
                    >
                      {simRunning ? <Pause size={12} /> : <Play size={12} />} {simRunning ? "Pause" : "Play"}
                    </button>
                    <button className="btn-sm" onClick={handleStepSim}><StepForward size={12} /> +10m</button>
                    <button className="btn-sm" onClick={handleResetSim}><RotateCcw size={12} /> Reset</button>
                    <select value={speedMs} onChange={(e) => setSpeedMs(Number(e.target.value))}>
                      <option value={1200}>0.5×</option>
                      <option value={600}>1×</option>
                      <option value={300}>2×</option>
                      <option value={150}>4×</option>
                    </select>
                    <button className="btn-sm" onClick={() => setResetSignal((s) => s + 1)} title="Reset Camera (C)">Fit Terrain</button>
                    <button className="btn-sm" onClick={() => setViewMode((m) => (m === "3d" ? "2d" : "3d"))} title="Toggle 2D/3D (M)">
                      {viewMode === "3d" ? "2D" : "3D"}
                    </button>
                    <button className="btn-sm" onClick={() => setFullScreenSim((f) => !f)} title="Full-screen (F)">
                      {fullScreenSim ? "Exit Full" : "Expand"}
                    </button>
                  </div>

                  {viewMode === "3d" ? (
                    <Terrain3D
                      staticGrids={context?.static_grids ?? null}
                      fireGrid={
                        opMode === "forecast" && forecastFrames[forecastIdx]
                          ? forecastFrames[forecastIdx].grid
                          : liveFireGrid ?? context?.initial_fire_grid ?? null
                      }
                      riskGrid={riskGridFor3D}
                      units={opMode === "containment" ? unitsToShow : []}
                      weather={context?.weather_timeline[0]?.weather ?? null}
                      activeLayer={activeLayer}
                      riskOpacity={0.75}
                      exaggeration={1.0}
                      visualTheme={visualTheme}
                      quality={quality}
                      cameraPreset={cameraPreset}
                      resetSignal={resetSignal}
                      selectedCell={selectedCell}
                      selectedGeoUnit={selectedGeoUnit}
                      geoFocusSignal={geoFocusSignal}
                      showBoundaries={showBoundaries}
                      onSelectGeoUnit={(uid) => {
                        if (selectedGeoUnit === uid) {
                          setSelectedGeoUnit(null);
                          setSelectedCell(null);
                        } else {
                          setSelectedGeoUnit(uid);
                          setSelectedCell(null);
                          setGeoFocusSignal((s) => s + 1);
                        }
                      }}
                      onSelectCell={(r, c) => {
                        if (ignitionMode === "manual") {
                          setSelectedCell({ r, c });
                          setManualCells((prev) => {
                            const exists = prev.some((p) => p.row === r && p.col === c);
                            return exists ? prev.filter((p) => !(p.row === r && p.col === c)) : [...prev, { row: r, col: c }];
                          });
                        } else if (opMode === "ignition") {
                          setSelectedCell({ r, c });
                        }
                      }}
                    />
                  ) : (
                    <GridCanvas
                      grid={context?.static_grids.vegetation_density ?? null}
                      fireGrid={liveFireGrid ?? context?.initial_fire_grid}
                      units={unitsToShow}
                      layer={activeLayer}
                    />
                  )}
                </div>

                <div className="panel-card">
                  {selectedGeoUnit && context && (() => {
                    const idx = parseInt(selectedGeoUnit.replace("U", ""), 10) - 1;
                    const r0 = Math.floor(idx / 4) * 16;
                    const c0 = (idx % 4) * 16;
                    let active = 0, burned = 0, sumElev = 0, sumVeg = 0, sumMoist = 0, sumProb = 0, maxProb = 0;
                    let maxCell = `(${r0}, ${c0})`;
                    const fg = liveFireGrid ?? context.initial_fire_grid;
                    const ign = mlMaps.ignition?.risk_grid;
                    for (let r = r0; r < r0 + 16; r++) {
                      for (let c = c0; c < c0 + 16; c++) {
                        const fs = fg[r]?.[c] ?? 0;
                        if (fs === 1) active++;
                        if (fs === 2) burned++;
                        sumElev += context.static_grids.elevation?.[r]?.[c] ?? 0;
                        sumVeg += context.static_grids.vegetation_density?.[r]?.[c] ?? 0;
                        sumMoist += context.static_grids.moisture?.[r]?.[c] ?? 0;
                        const p = ign?.[r]?.[c] ?? 0;
                        sumProb += p;
                        if (p > maxProb) { maxProb = p; maxCell = `(${r}, ${c})`; }
                      }
                    }
                    const status = active > 0 ? "Active Fire" : burned > 0 ? "Previously Burned" : "Not Ignited";
                    return (
                      <div style={{ marginBottom: 12, paddingBottom: 10, borderBottom: "1px solid var(--border)" }}>
                        <div className="panel-header">
                          <h3>Region {selectedGeoUnit} (256 ha)</h3>
                          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                            <span className="badge badge-amber">{status}</span>
                            <button className="btn-sm" onClick={() => setSelectedGeoUnit(null)}>Back to Overview</button>
                          </div>
                        </div>
                        <div className="kv-row"><span>Active / Burned:</span><span>{active} / {burned} ha</span></div>
                        <div className="kv-row"><span>Mean / Max Cell Ign Prob:</span><span>{(sumProb / 256 * 100).toFixed(2)}% / {(maxProb * 100).toFixed(2)}%</span></div>
                        <div className="kv-row"><span>Highest-Risk Cell:</span><span>{maxCell}</span></div>
                        <div className="kv-row"><span>Avg Elev / Veg / Moist:</span><span>{(sumElev / 256).toFixed(0)}m / {(sumVeg / 256).toFixed(2)} / {(sumMoist / 256).toFixed(1)}%</span></div>
                        {mlMaps.ignition && (
                          <button
                            className="btn-sm"
                            style={{ marginTop: 6 }}
                            onClick={async () => {
                              if (!mlMaps.ignition || !context) return;
                              const res = await firelineApi.explainIgnition({
                                ignition_risk_grid: mlMaps.ignition.risk_grid,
                                elevation_grid: context.static_grids.elevation ?? [],
                                vegetation_grid: context.static_grids.vegetation_density ?? [],
                                moisture_grid: context.static_grids.moisture ?? [],
                                weather: (context.weather_timeline[0]?.weather ?? {}) as unknown as Record<string, number>,
                                unit_id: selectedGeoUnit,
                              });
                              setXaiExplanation(res);
                            }}
                          >
                            Explain Ignition Risk
                          </button>
                        )}
                        {xaiExplanation && (
                          <div style={{ marginTop: 8, padding: 8, borderRadius: 6, background: "rgba(255,255,255,0.03)", fontSize: "0.75rem" }}>
                            <div><strong>{xaiExplanation.target}</strong> • Risk: {(xaiExplanation.predicted_risk * 100).toFixed(1)}% (Ref: {(xaiExplanation.reference_risk * 100).toFixed(1)}%)</div>
                            <div className="muted" style={{ marginBottom: 4 }}>{xaiExplanation.methodology}</div>
                            {xaiExplanation.factors_increasing?.slice(0, 3).map((f: any) => (
                              <div key={f.feature} style={{ color: "#f87171" }}>+ {f.feature}: {f.value} (ref {f.reference})</div>
                            ))}
                            {xaiExplanation.factors_decreasing?.slice(0, 3).map((f: any) => (
                              <div key={f.feature} style={{ color: "#4ade80" }}>− {f.feature}: {f.value} (ref {f.reference})</div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })()}
                  {opMode === "ignition" && (
                    <div style={{ marginBottom: 12, paddingBottom: 10, borderBottom: "1px solid var(--border)" }}>
                      <div className="panel-header"><h3>Ignition Intelligence &amp; What-If</h3></div>
                      {selectedCell ? (
                        <div style={{ fontSize: "0.8rem", display: "flex", flexDirection: "column", gap: 6 }}>
                          <div>Cell ({selectedCell.r}, {selectedCell.c}) • Prob: <strong>{((mlMaps.ignition?.risk_grid[selectedCell.r]?.[selectedCell.c] ?? 0) * 100).toFixed(2)}%</strong></div>
                          <div className="compact-toolbar">
                            <label className="muted">Temp {whatIfTemp}°C <input type="range" min="15" max="45" value={whatIfTemp} onChange={(e) => setWhatIfTemp(Number(e.target.value))} /></label>
                            <label className="muted">RH {whatIfHumidity}% <input type="range" min="10" max="90" value={whatIfHumidity} onChange={(e) => setWhatIfHumidity(Number(e.target.value))} /></label>
                            <label className="muted">Wind {whatIfWind}m/s <input type="range" min="0" max="20" value={whatIfWind} onChange={(e) => setWhatIfWind(Number(e.target.value))} /></label>
                          </div>
                          <div className="compact-toolbar">
                            <button
                              className="btn-sm"
                              onClick={async () => {
                                if (!context?.static_grids.elevation || !context.static_grids.vegetation_density || !context.static_grids.moisture) return;
                                const baseW = context.weather_timeline[0]?.weather;
                                if (!baseW) return;
                                const res = await firelineApi.predictRisk("ignition", {
                                  elevation_grid: context.static_grids.elevation,
                                  vegetation_grid: context.static_grids.vegetation_density,
                                  moisture_grid: context.static_grids.moisture,
                                  fire_grid: context.initial_fire_grid,
                                  asset_value_grid: context.static_grids.asset_values,
                                  weather: { ...baseW, temperature_c: whatIfTemp, humidity_pct: whatIfHumidity, wind_speed_mps: whatIfWind },
                                });
                                setWhatIfProb(res.risk_grid[selectedCell.r]?.[selectedCell.c] ?? 0);
                              }}
                            >
                              Recalculate What-If
                            </button>
                            <button
                              className="btn-sm btn-accent"
                              onClick={() => {
                                const customGrid = Array.from({ length: 64 }, () => Array(64).fill(0));
                                customGrid[selectedCell.r][selectedCell.c] = 1;
                                setLiveFireGrid(customGrid);
                                setOpMode("forecast");
                                setActiveLayer("propagation");
                              }}
                            >
                              Simulate Ignition Here
                            </button>
                          </div>
                          {whatIfProb !== null && <div className="muted">Updated Prob: {(whatIfProb * 100).toFixed(2)}%</div>}
                        </div>
                      ) : (
                        <div className="muted">Click any terrain cell on the 3D map to inspect ignition risk &amp; run What-If analysis.</div>
                      )}
                    </div>
                  )}
                  {opMode === "forecast" && (
                    <div style={{ marginBottom: 12, paddingBottom: 10, borderBottom: "1px solid var(--border)" }}>
                      <div className="panel-header"><h3>Wildfire Forecasting Time Machine</h3></div>
                      <div className="compact-toolbar">
                        <select value={forecastSteps} onChange={(e) => setForecastSteps(Number(e.target.value))}>
                          <option value={3}>30 min (3 steps)</option>
                          <option value={6}>1 hr (6 steps)</option>
                          <option value={18}>3 hr (18 steps)</option>
                          <option value={36}>6 hr (36 steps)</option>
                          <option value={72}>12 hr (72 steps)</option>
                        </select>
                        <button
                          className="btn-sm btn-accent"
                          onClick={async () => {
                            if (!context?.static_grids.elevation || !context.static_grids.vegetation_density || !context.static_grids.moisture) return;
                            const w = context.weather_timeline[0]?.weather;
                            if (!w) return;
                            await firelineApi.setStrategy("none");
                            const initRes = await firelineApi.initializeSimulation({
                              random_seed: seed,
                              fire_grid: liveFireGrid ?? context.initial_fire_grid,
                              elevation_grid: context.static_grids.elevation,
                              vegetation_grid: context.static_grids.vegetation_density,
                              moisture_grid: context.static_grids.moisture,
                              weather: w,
                              agents: [],
                            });
                            const frames = [{ step: 0, grid: initRes.fire_grid, burned: initRes.metrics.burned_area_ha, active: initRes.metrics.active_fire_cells }];
                            for (let s = 1; s <= forecastSteps; s++) {
                              const st = await firelineApi.stepSimulation(1);
                              frames.push({ step: st.simulation_step, grid: st.fire_grid, burned: st.metrics.burned_area_ha, active: st.metrics.active_fire_cells });
                            }
                            setForecastFrames(frames);
                            setForecastIdx(frames.length - 1);
                          }}
                        >
                          Run Forecast
                        </button>
                        <button
                          className="btn-sm"
                          onClick={() => {
                            setOpMode("containment");
                            setActiveLayer("vegetation");
                          }}
                        >
                          Plan Containment Strategy
                        </button>
                      </div>
                      {forecastFrames.length > 0 && (
                        <div style={{ fontSize: "0.8rem" }}>
                          <input type="range" min="0" max={forecastFrames.length - 1} value={forecastIdx} onChange={(e) => setForecastIdx(Number(e.target.value))} style={{ width: "100%" }} />
                          <div className="muted">T+{forecastFrames[forecastIdx].step * 10} min • Burned: {forecastFrames[forecastIdx].burned} ha • Active: {forecastFrames[forecastIdx].active}</div>
                        </div>
                      )}
                    </div>
                  )}
                  {!selectedGeoUnit && (
                    <div style={{ maxHeight: 540, overflowY: "auto", paddingRight: 4 }}>
                      <RegionalIntelligencePanel
                        data={regionalIntel}
                        agents={unitsToShow}
                        onSelectUnit={(uid) => {
                          setSelectedGeoUnit(uid);
                          setSelectedCell(null);
                          setGeoFocusSignal((s) => s + 1);
                        }}
                        showNetworkOverlay={showNetworkOverlay}
                        onToggleNetworkOverlay={() => setShowNetworkOverlay((v) => !v)}
                      />
                    </div>
                  )}
                </div>
              </div>

              <div className="bottom-grid-4">
                <div className="chart-card">
                  <div className="chart-title"><span>Wildfire Progression</span><span>ha</span></div>
                  <div className="chart-val">{simMetrics?.burned_area_ha ?? 0} ha</div>
                  <Sparkline data={history.map((h) => h.burned)} color="#f97316" />
                </div>
                <div className="chart-card">
                  <div className="chart-title"><span>Active Fire Trend</span><span>cells</span></div>
                  <div className="chart-val">{simMetrics?.active_fire_cells ?? 0} cells</div>
                  <Sparkline data={history.map((h) => h.active)} color="#ef4444" />
                </div>
                <div className="chart-card">
                  <div className="chart-title"><span>Unit Travel Distance</span><span>m</span></div>
                  <div className="chart-val">{Math.round((simMetrics?.agent_travel_distance_cells ?? 0) * 100)} m</div>
                  <Sparkline data={history.map((h) => h.travel)} color="#38bdf8" />
                </div>
                <div className="chart-card">
                  <div className="chart-title"><span>Simulation Steps</span><span>10m/step</span></div>
                  <div className="chart-val">{simStep} steps</div>
                  <Sparkline data={history.map((h) => h.step)} color="#4ade80" />
                </div>
              </div>
              <div className="panel" style={{ marginTop: 16 }}>
                <div className="panel-header">
                  <h2>Live Mission Events</h2>
                  <div className="filter-tabs">
                    {["All", "Critical", "Operations", "Information"].map((tab) => (
                      <button
                        key={tab}
                        className={eventFilter === tab ? "tab-btn active" : "tab-btn"}
                        onClick={() => setEventFilter(tab)}
                      >
                        {tab}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="events-table-wrap">
                  <table className="events-table">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>Event</th>
                        <th>Unit/Loc</th>
                        <th>Description</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredEvents.map((ev, i) => (
                        <tr key={i}>
                          <td>{ev.time}</td>
                          <td style={{ color: ev.type === "Critical" ? "#ef4444" : ev.type === "Operations" ? "#4ade80" : "#a3a3a3" }}>{ev.type}</td>
                          <td>{ev.unit}</td>
                          <td>{ev.desc}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {section === "predictive" && (
            <div className="two-col-grid">
              <TopRiskTable grid={mlMaps.propagation?.risk_grid ?? null} title="Top 10 Next-10-Min Propagation Cells" isCalibrated={true} />
              <TopRiskTable grid={mlMaps.vulnerability?.risk_grid ?? null} title="Top 10 Asset Vulnerability Cells" isCalibrated={false} />
            </div>
          )}

          {section === "resources" && (
            <div className="units-grid">
              {unitsToShow.map((u) => (
                <div key={u.unit_id} className="panel-card">
                  <div className="panel-header">
                    <h3><Shield size={14} /> {u.unit_id}</h3>
                    <span className="badge badge-blue">{u.status}</span>
                  </div>
                  <div className="kv-row"><span>Type:</span><span>{u.unit_type}</span></div>
                  <div className="kv-row"><span>Position:</span><span>({u.row}, {u.col})</span></div>
                  <div className="kv-row"><span>Capacity:</span><span>{(u.capacity * 100).toFixed(0)}%</span></div>
                </div>
              ))}
            </div>
          )}

          {section === "comparison" && <StrategyComparison />}

          {section === "validation" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="panel" style={{ padding: 14 }}>
                <div className="panel-header">
                  <h2>Synthetic training data</h2>
                  <a href="/">Open command overview to upload a dataset</a>
                </div>
                {dataset && (
                  <div style={{ fontSize: "0.8rem", color: "#A1A1AA" }}>
                    Active: <strong style={{ color: "#FAFAFA" }}>{dataset.name}</strong> ({dataset.dataset_id}) · Files: {dataset.files?.length ?? 1}
                  </div>
                )}
              </div>
              <QualityAndMetricsPanel quality={dataset?.quality_report ?? null} />
            </div>
          )}
        </div>
      </div>

      {cmdOpen && (
        <div className="cmd-backdrop" onClick={() => setCmdOpen(false)}>
          <div className="cmd-modal" onClick={(e) => e.stopPropagation()}>
            <input
              autoFocus
              className="cmd-input"
              placeholder="Command Palette (Ctrl+K): jump to section or event..."
              value={cmdQuery}
              onChange={(e) => setCmdQuery(e.target.value)}
            />
            {[
              { label: "Command Overview", action: () => setSection("overview") },
              { label: "Predictive Intelligence", action: () => setSection("predictive") },
              { label: "Resource Management", action: () => setSection("resources") },
              { label: "Strategy Comparison", action: () => setSection("comparison") },
              { label: "Data & Model Validation", action: () => setSection("validation") },
              { label: "Reset Camera (C)", action: () => setResetSignal((s) => s + 1) },
              { label: "Toggle 2D / 3D (M)", action: () => setViewMode((m) => (m === "3d" ? "2d" : "3d")) },
            ]
              .filter((item) => item.label.toLowerCase().includes(cmdQuery.toLowerCase()))
              .map((item) => (
                <div
                  key={item.label}
                  className="cmd-item"
                  onClick={() => {
                    item.action();
                    setCmdOpen(false);
                  }}
                >
                  <span>{item.label}</span>
                  <span className="muted">Enter</span>
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function App() {
  return (
    <DashboardErrorBoundary>
      <AppInner />
    </DashboardErrorBoundary>
  );
}

export default App;
