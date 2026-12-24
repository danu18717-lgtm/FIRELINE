import {
  Component,
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  Activity,
  BarChart3,
  Clock,
  Database,
  Layers,
  Shield,
  Truck,
  Flame,
  Upload,
  RotateCcw,
  Play,
  Pause,
  Focus,
} from "lucide-react";
import { Terrain3D, type CameraPreset } from "./components/Terrain3D";
import type { StaticTerrainGrids } from "./types/fireline";
import "./command.css";
import { ScenarioEvidence, WeatherStrip, type Conditions } from "./components/ScenarioEvidence";
import {
  CommandIntelligence,
  edgeId,
  type Edge,
  type Forecast,
  type Advice,
} from "./components/CommandIntelligence";

const Forest = memo(Terrain3D);
const api = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
const engines: Record<string, string> = {
  operational_ml: "Operational ML",
  adaptive_ml: "Adaptive ML",
  physics_only: "Physics Only",
};
const labels: Record<string, string> = {
  fuel_density: "fuel density",
  moisture: "fuel moisture",
  slope_deg: "slope",
  wind_toward_target_ms: "wind speed and direction",
  distance_m: "cell spacing",
};
const defaultDataset = "FIRELINE_Mountain_Test";
const references = {
  [defaultDataset]: "Mountain Test",
  organizer_dataset: "Organizer",
  Fireline_Training_Dataset_v2: "Synthetic training",
};
type Options = Record<string, (string | number)[]>;
export type Resource = {
  assigned_geo_unit?: string;
  eta_min?: number;
  unit_id: string;
  row: number;
  col: number;
  status: string;
  unit_type?: string;
  litres?: number;
  target?: number[];
  remaining_capacity_cells: number;
  remaining_cooldown: number;
  distance_travelled_cells: number;
  suppressed_cells: number;
};
type Region = {
  new_ignitions?: number | null;
  suppressed?: number;
  active_delta: number | null;
  severity: string;
  threat_category: string;
  reason: string;
  intervention: string;
  score_parts: Record<string, number>;
  access_min: number | null;
  exposed_cells: number | null;
  unit_id: string;
  priority_rank: number;
  vulnerability_score: number | null;
  estimated_burning_cells: number;
  predicted_new_60m: number;
  threat_score: number;
  observation_coverage: number | null;
};
export type Snapshot = {
  conditions: Conditions;
  validation?: Record<string,(number|null)[]>;
  ignition_error?: string;
  ignition_grid?: number[][] | null;
  available_resources?: number;
  spread?: Forecast;
  origin?: string;
  strategy?: string;
  recommendations?: Record<string, Advice>;
  info: {
    can_seed?: boolean;
    shape: number[];
    present: string[];
    missing: string[];
    modes: string[];
    derived: string[];
    notes: string[];
    ignored: string[];
    ap: number | null;
    gains: Record<string, number | null>;
  };
  step: number;
  session?: string;
  fire: number[][] | null;
  resources: Resource[];
  regions: Region[];
  layers?: StaticTerrainGrids;
};
async function request(path: string, body?: object) {
  const res = await fetch(api + path, {
    signal: AbortSignal.timeout(90000),
    ...(!body
      ? {}
      : body instanceof FormData
        ? { method: "POST", body }
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || !data)
    throw Error(
      data?.detail ||
        data?.message ||
        "Invalid server response (" +
          res.status +
          "). Retry or check the backend.",
    );
  return data;
}
function validate(x: Snapshot, initial: boolean) {
  const [h, w] = x?.info?.shape ?? [];
  const grid = (g: number[][] | undefined) =>
    Array.isArray(g) &&
    g.length === h &&
    g.every(
      (r) => Array.isArray(r) && r.length === w && r.every(Number.isFinite),
    );
  if (
    !h ||
    !w ||
    !Number.isInteger(x.step) ||
    !Array.isArray(x.resources) ||
    !Array.isArray(x.regions) ||
    ![
      x.info.present,
      x.info.missing,
      x.info.modes,
      x.info.derived,
      x.info.ignored,
      x.info.notes,
    ].every((a) => Array.isArray(a) && a.every((f) => typeof f === "string")) ||
    !x.info.gains ||
    (initial
      ? !grid(x.layers?.elevation ?? undefined)
      : !x.session ||
        !x.spread ||
        !grid(x.fire ?? undefined) ||
        x.regions.length !== 16) ||
    (x.fire !== null && !grid(x.fire)) ||
    x.resources.some(
      (u) => !u?.unit_id || !Number.isFinite(u.row) || !Number.isFinite(u.col),
    ) ||
    x.regions.some(
      (r) => !r?.unit_id || (!initial && !Number.isFinite(r.threat_score)),
    )
  )
    throw Error("Incomplete command response. Retry initialization.");
  return x;
}
function SectionContent({ render }: { render: () => ReactNode }) {
  return render();
}
class Section extends Component<
  { children: () => ReactNode },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? (
      <div role="alert">
        Section unavailable.{" "}
        <button onClick={() => this.setState({ failed: false })}>
          Retry section
        </button>
      </div>
    ) : (
      <SectionContent render={this.props.children} />
    );
  }
}
function preview(
  layers: Snapshot["layers"],
  shape: number[],
): StaticTerrainGrids | undefined {
  if (!layers || shape.every((n) => n === 64)) return layers;
  function sample<T>(g: T[][]) {
    return Array.from({ length: 64 }, (_, r) =>
      Array.from(
        { length: 64 },
        (_, c) =>
          g[Math.round((r * (shape[0] - 1)) / 63)][
            Math.round((c * (shape[1] - 1)) / 63)
          ],
      ),
    );
  }
  return {
    elevation: layers.elevation ? sample(layers.elevation) : null,
    vegetation_density: layers.vegetation_density
      ? sample(layers.vegetation_density)
      : null,
    moisture: layers.moisture ? sample(layers.moisture) : null,
    water_barriers: layers.water_barriers
      ? sample(layers.water_barriers)
      : null,
    road_barriers: layers.road_barriers ? sample(layers.road_barriers) : null,
    settlement_locations: layers.settlement_locations
      ? sample(layers.settlement_locations)
      : null,
    asset_values: layers.asset_values ? sample(layers.asset_values) : null,
    land_cover: layers.land_cover && sample(layers.land_cover),
    fuel_density: layers.fuel_density && sample(layers.fuel_density),
    slope_deg: layers.slope_deg && sample(layers.slope_deg),
  };
}
export default function Command() {
  const [datasets, setDatasets] = useState<Record<string, string>>(references);
  const [source, setSource] = useState<string>(defaultDataset),
    [id, setId] = useState("");
  const [options, setOptions] = useState<Options>({}),
    [scenario, setScenario] = useState(""),
    [checkpoint, setCheckpoint] = useState<string | number>("");
  const [base, setBase] = useState<Snapshot>(),
    [live, setLive] = useState<Snapshot>();
  const [ready, setReady] = useState(false),
    [running, setRunning] = useState(false);
  const [mode, setMode] = useState(""),
    [strategy, setStrategy] = useState("nearest_greedy");
  const [busy, setBusy] = useState(""),
    [error, setError] = useState("");
  const [region, setRegion] = useState<string | null>(null),
    [preset, setPreset] = useState<CameraPreset>("overview");
  const [ignition, setIgnition] = useState<number[] | null>(null);
  const [placing, setPlacing] = useState(false);
  const [layer, setLayer] = useState<"vegetation"|"propagation"|"ignition">("vegetation");
  const [markers, setMarkers] = useState(true);
  const [overlay, toggle] = useState(false);
  const [link, setLink] = useState<string | null>(null);
  const [horizon, setHorizon] = useState("60");
  function choose(zone: string | null) {
    setRegion(zone);
    setLink(null);
  }
  function pick(edge: Edge) {
    setPreset("overview");
    setFit(value => value + 1);
    setRegion(edge.source);
    setLink(edgeId(edge));
    toggle(true);
  }
  const forecast = live?.spread?.horizons[horizon];
  const selectedEdge = forecast?.edges.find((e) => edgeId(e) === link);
  const [fit, setFit] = useState(0),
    [height, setHeight] = useState(1);
  const lock = useRef(false),
    retry = useRef(() => {});
  const ignitionPeak = useMemo(() => {
    const scores = live?.ignition_grid?.flat();
    if (!scores) return null;
    const peak = Math.max(...scores), i = scores.indexOf(peak);
    return peak > 0 ? "Peak model score " + peak.toFixed(4) + " at (" + Math.floor(i / 64) + ", " + i % 64 + ")" : "No positive scores";
  }, [live?.ignition_grid]);
  const state = live ?? base,
    info = base?.info;
  const layers = useMemo(
    () => base && preview(base.layers, base.info.shape),
    [base],
  );
  const units = useMemo(
    () =>
      state?.resources.map((u) => ({
        ...u,
        unit_type: u.unit_type ?? "Crew",
        capacity: u.remaining_capacity_cells ?? u.litres,
      })) ?? [],
    [state],
  );
  async function task(label: string, fn: () => Promise<void>) {
    if (lock.current) return;
    lock.current = true;
    retry.current = () => void task(label, fn);
    setBusy(label);
    setError("");
    try {
      await fn();
    } catch (e) {
      setRunning(false);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      lock.current = false;
      setBusy("");
    }
  }
  function clear() {
    setIgnition(null);
    setPlacing(false);
    setLayer("vegetation");
    setRunning(false);
    setLive(undefined);
    setBase(undefined);
    toggle(false);
    setHorizon("60");
    setQuery("");
    setReady(false);
    choose(null);
    setMode("");
    setPreset("overview");
  }
  async function review(
    key: string,
    sc: string,
    cp: string | number,
    show = false,
  ) {
    clear();
    setScenario(sc);
    setCheckpoint(cp);
    const result = validate(
      await request("/command/" + key, { scenario: sc, checkpoint: cp }),
      true,
    );
    setBase(result);
    setMode(result.info.modes[0] ?? "");
    setReady(show);
  }
  function load(name: string, file?: File) {
    void task(
      file ? "Uploading and processing dataset" : "Reviewing dataset",
      async () => {
        clear();
        setOptions({});
        setSource(name);
        setId("");
        let key = name;
        if (file) {
          const form = new FormData();
          form.append("file", file);
          key = (await request("/datasets/upload", form)).dataset_id;
          setDatasets((prev) => ({ ...prev, [key]: file.name }));
          setSource(key);
          setBusy("Uploaded · reviewing attributes");
        } else if (name in references)
          key = (await request("/command/reference/" + name)).dataset_id;
        const opts: Options = await request("/command/" + key);
        const sc = Object.keys(opts)[0];
        if (
          !sc ||
          !Object.values(opts).every((v) => Array.isArray(v) && v.length)
        )
          throw Error("No usable checkpoints found.");
        setId(key);
        setOptions(opts);
        await review(key, sc, opts[sc][0], !file);
      },
    );
  }
  useEffect(() => {
    load(defaultDataset);
  }, []);
  function setStart(cell: number[] | null) {
    void task("Reviewing ignition", async () => {
      const result = validate(await request("/command/" + id, {scenario, checkpoint, ignition:cell}), true);
      setIgnition(cell);
      setPlacing(false);
      setBase(result);
      setLive(undefined);
      setMode(result.info.modes[0] ?? "");
      setLayer("vegetation");
      choose(null);
    });
  }
  function initialize() {
    setRunning(false);
    void task("Initializing simulation", async () => {
      const next = validate(
        await request("/command/" + id, {
          scenario,
          checkpoint,
          mode,
          ignition,
          strategy: dispatch ? strategy : "none",
        }),
        false,
      );
      setLive(next);
      choose(null);
    });
  }
  function changeStrategy(value: string) {
    if (!live) {
      setStrategy(value);
      return;
    }
    void task("Reassessing dispatch", async () => {
      const result = validate(
        await request(
          "/command/session/" +
            live.session +
            "/" +
            live.step +
            "/strategy?strategy=" +
            value,
          {},
        ),
        false,
      );
      if (result.step !== live.step || result.strategy !== value)
        throw Error("Unexpected dispatch response. Initialize again.");
      setLive(result);
      setStrategy(value);
    });
  }
  function step() {
    if (!live) return;
    void task("Advancing 10 minutes", async () => {
      const next = validate(
        await request(
          "/command/session/" +
            live.session +
            "/" +
            live.step +
            "?strategy=" +
            (live.strategy ?? strategy),
          {},
        ),
        false,
      );
      if (next.session !== live.session || next.step !== live.step + 1)
        throw Error("Unexpected step. Initialize again.");
      setLive(next);
      if (!next.spread?.horizons[horizon].edges.some(e => edgeId(e) === link)) setLink(null);
    });
  }
  useEffect(() => {
    if (!running || busy || error) return;
    const timer = setTimeout(step, 900);
    return () => clearTimeout(timer);
  }, [running, busy, live, strategy, error]);
  const frozen = !!busy || running;
  const cells = state?.fire?.flat(),
    active = cells?.filter((v) => v === 1).length,
    affected = cells?.filter((v) => v > 0).length;
  const suppressed = units.reduce((n, u) => n + (u.suppressed_cells ?? 0), 0);
  const dispatch =
    !!mode && units.some((u) => u.remaining_capacity_cells != null);
  const missing = info?.missing.map((f) => labels[f]).join(", ");
  const reason = !ready
    ? "Generate the environment first"
    : !mode
      ? "Prediction unavailable for these inputs"
      : !live
        ? "Initialize the selected engine first"
        : "";
  const [focus, setFocus] = useState("overview");
  const [query, setQuery] = useState("");
  const match = (value: string) =>
    value.toLowerCase().includes(query.trim().toLowerCase());
  const dashboard = useRef<HTMLElement>(null);
  function jump(target: string) {
    setFocus(target);
    if (target === "overview") dashboard.current?.scrollTo({ top: 0, behavior: "smooth" });
    else
      document
        .getElementById(target)
        ?.scrollIntoView({ block: "start", behavior: "smooth" });
  }
  return (
    <div className="command-shell restored">
      <aside className="sidebar">
        <div className="brand-icon" title="FIRELINE">
          <Flame size={20} color="#f97316" />
        </div>
        <nav className="nav-list" aria-label="Command navigation">
          {(
            [
              ["overview", "Command Overview", Activity],
              ["regions", "Regional Intelligence", Layers],
              ["resources", "Resource Management", Truck],
            ] as const
          ).map(([key, title, Icon]) => (
            <button
              key={key}
              className={"nav-btn" + (focus === key ? " active" : "")}
              title={title}
              aria-label={title}
              disabled={!ready && key !== "overview"}
              onClick={() => jump(key)}
            >
              <Icon size={18} />
            </button>
          ))}
          <a
            href="?workspace=analysis#comparison"
            className="nav-btn"
            title="Synthetic Strategy Comparison"
            aria-label="Synthetic Strategy Comparison"
          >
            <BarChart3 size={18} />
          </a>
          <button
            title="Dataset Manager"
            aria-label="Dataset Manager"
            className={"nav-btn" + (focus === "datasets" ? " active" : "")}
            onClick={() => {
              jump("overview");
              setFocus("datasets");
              const el = document.querySelector("details.attributes");
              if (el) el.setAttribute("open", "");
            }}
          >
            <Database size={18} />
          </button>
        </nav>
        <a
          href="?workspace=analysis"
          className="nav-btn"
          title="Synthetic analysis"
          aria-label="Synthetic analysis"
        >
          <Activity size={17} />
        </a>
      </aside>
      <div className="command">
        <header className="top-nav">
          <div className="breadcrumb">
            <span>FIRELINE</span> &gt; <strong>Command Overview</strong>
          </div>
          <input
            type="search"
            className="search-input"
            aria-label="Filter regions and units"
            placeholder="Filter regions / units..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <output
            aria-live="polite"
            className={"status-pill" + (busy ? " working" : "")}
          >
            {busy ||
              (running
                ? "Simulation running"
                : live
                  ? "Simulation paused"
                  : ready
                    ? "Environment ready"
                    : base
                      ? "Attributes reviewed"
                      : "Select dataset")}
          </output>
          <label>
            <select
              aria-label="Dataset"
              disabled={frozen}
              value={source}
              onChange={(e) => load(e.target.value)}
            >
              {Object.entries(datasets).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label className="upload">
            <Upload size={15} /> Add Dataset
            <input
              disabled={frozen}
              type="file"
              accept=".zip,.csv,.json"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) load(source, f);
                e.target.value = "";
              }}
            />
          </label>
          <button
            className="primary"
            disabled={frozen || !ready || !mode}
            onClick={initialize}
            title="Initialize the selected simulation"
          >
            Launch Simulation
          </button>
        </header>
        <main className="dashboard-scroll" ref={dashboard} aria-label="Command dashboard">
        {error && (
          <div role="alert">
            {error}{" "}
            <button disabled={frozen} onClick={() => retry.current()}>
              Retry
            </button>
          </div>
        )}
        <section id="datasets" className="bar">
          <strong>Scenario Setup</strong>
          <label>
            Scenario
            <select
              disabled={frozen || !id}
              value={scenario}
              onChange={(e) => {
                const s = e.target.value;
                void task("Reviewing scenario", () =>
                  review(id, s, options[s][0]),
                );
              }}
            >
              {Object.keys(options).map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </label>
          <label>
            Checkpoint
            <select
              disabled={frozen || !id}
              value={checkpoint}
              onChange={(e) => {
                const cp = options[scenario][e.target.selectedIndex];
                void task("Reviewing checkpoint", () =>
                  review(id, scenario, cp),
                );
              }}
            >
              {options[scenario]?.map((c) => (
                <option value={c} key={c}>
                  {typeof c === "number" ? c * 10 + " min" : c}
                </option>
              ))}
            </select>
          </label>
          <button
            disabled={!base || frozen}
            onClick={() =>
              void task("Generating environment", () =>
                review(id, scenario, checkpoint, true),
              )
            }
          >
            Generate Environment
          </button>
        </section>
        {ready && (
          <div className="compact-toolbar shortcuts">
            {(
              [
                ["overview", "Live Wildfire Operations"],
                ["regions", "Regional Intelligence"],
                ["resources", "Intelligent Containment"],
              ] as const
            ).map(([key, title]) => (
              <button
                key={key}
                className={focus === key ? "primary" : ""}
                onClick={() => jump(key)}
              >
                {title}
              </button>
            ))}
          </div>
        )}
        {info && (
          <Section>
            {() => (
              <>
                <details
                  className="attributes"
                  open={!ready || !!info.missing.length}
                >
                  <summary>
                    Attribute intelligence · {info.present.length}/5 predictive
                    inputs ({info.present.length * 20}%) ·{" "}
                    {info.shape.join(" × ")} cells{" "}
                    <b
                      className={
                        !mode ? "unavailable" : missing ? "caution" : ""
                      }
                    >
                      {mode ? engines[mode] : "Prediction unavailable"}
                    </b>
                  </summary>
                  <div>
                    Available ·{" "}
                    {info.present.map((f) => labels[f]).join(", ") || "None"}
                    {" · "}
                    Derived ·{" "}
                    {info.derived.map((f) => labels[f]).join(", ") || "None"}
                    {" · "}
                    Ignored terrain columns ·{" "}
                    {info.ignored.join(", ") || "None"}
                  </div>
                  <div>
                    Forest supported ·{" "}
                    {mode
                      ? "Spread and regional forecasting supported"
                      : "Prediction unavailable"}{" "}
                    ·{" "}
                    {dispatch
                      ? "Containment supported"
                      : "Dispatch unavailable"}
                  </div>
                  {missing && (
                    <div className="caution">
                      {mode ? "Partial support" : "Missing inputs"} · Provide{" "}
                      {missing}.{" "}
                      {info.missing
                        .map((f) =>
                          info.gains[f] != null
                            ? labels[f] + " ΔAP " + info.gains[f]
                            : "",
                        )
                        .join(" ")}
                    </div>
                  )}
                  <div title="Average precision on held-out examples for this feature combination">
                    Input completeness is separate from accuracy. Adaptive
                    validation AP {info.ap ?? "unavailable"}.{" "}
                    {mode === "operational_ml"
                      ? "Operational test AP 0.6155."
                      : ""}{" "}
                    {info.notes.join(" ")}
                  </div>
                </details>
              </>
            )}
          </Section>
        )}
        {base && !ready && (
          <p>
            The forest preview follows your selection. Generate the environment to enable simulation.
          </p>
        )}
        {state && (
          <>
            {ready && <>
            <div className="metrics kpi-grid-5">
              {(
                [
                  [
                    "Simulation Time",
                    state.step * 10 + " min",
                    "Step " + state.step,
                    Clock,
                    "#fbbf24",
                  ],
                  [
                    "Active Wildfire",
                    active == null ? "—" : active + (active === 1 ? " cell" : " cells"),
                    active == null
                      ? "No fire observation"
                      : active + " ha active",
                    Flame,
                    "#f43f5e",
                  ],
                  [
                    "Affected Area",
                    affected == null ? "—" : affected + " ha",
                    affected == null
                      ? "Area unavailable"
                      : affected -
                        (active ?? 0) -
                        suppressed +
                        " ha burned out",
                    Activity,
                    "#f97316",
                  ],
                  [
                    "Containment",
                    dispatch ? suppressed + " ha" : "—",
                    dispatch ? "Suppressed area" : "Dispatch unavailable",
                    Shield,
                    "#10b981",
                  ],
                  [
                    "Firefighting Units",
                    dispatch
                      ? units.filter((u) => u.status === "Available").length +
                        " available"
                      : units.length + " listed",
                    units.length + " units in dataset",
                    Truck,
                    "#22d3ee",
                  ],
                ] as const
              ).map(([title, value, detail, Icon, color]) => (
                <div
                  key={title}
                  className="kpi-card"
                  title="One simulation cell covers 1 ha. Affected area includes burning, burned out and suppressed cells."
                >
                  <div className="kpi-top">
                    {title}
                    <Icon size={15} color={color} />
                  </div>
                  <strong className="kpi-val">{value}</strong>
                  <span className="kpi-sub">{detail}</span>
                </div>
              ))}
            </div>
            <section className="bar">
              <label>
                Prediction engine
                <select aria-label="Prediction engine"
                  disabled={frozen || !mode}
                  value={mode}
                  onChange={(e) => {
                    setMode(e.target.value);
                    setLayer("vegetation");
                    setLive(undefined);
                    choose(null);
                  }}
                >
                  {!mode && <option value="">Unavailable</option>}
                  {Object.entries(engines).map(([k, v]) => (
                    <option
                      key={k}
                      disabled={!info?.modes.includes(k)}
                      value={k}
                    >
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Containment
                <select aria-label="Containment"
                  title={
                    dispatch
                      ? "Assign available resources"
                      : "No compatible capacity in cells available for dispatch"
                  }
                  disabled={frozen || !dispatch}
                  value={dispatch ? strategy : "none"}
                  onChange={(e) => changeStrategy(e.target.value)}
                >
                  <option value="none">No dispatch</option>
                  <option value="nearest_greedy">Nearest (recommended)</option>
                  <option value="priority_greedy">Priority</option>
                  <option value="improved_optimized">Optimized</option>
                  <option value="frontline">Frontline</option>
                </select>
              </label>
              <button
                className="primary"
                disabled={frozen || !mode}
                onClick={initialize}
              >
                Initialize
              </button>
              <button
                disabled={!live || (!running && !!busy)}
                onClick={() => setRunning(!running)}
              >
                {running ? (
                  <>
                    <Pause size={14} />
                    Pause
                  </>
                ) : (
                  <>
                    <Play size={14} />
                    Play
                  </>
                )}
              </button>
              <button disabled={!live || frozen} onClick={step}>
                +10m
              </button>
              <button disabled={!live || !!busy} onClick={initialize}>
                <RotateCcw size={14} />
                Reset
              </button>
              <span>{reason}</span>
              {info?.can_seed && <>
                <button disabled={frozen} aria-pressed={placing} onClick={()=>setPlacing(!placing)}>
                  {placing ? "Cancel placement" : "Place ignition"}
                </button>
                {placing && <span>Click a vegetated terrain cell to start a new simulation.</span>}
                {ignition && <button disabled={frozen} onClick={()=>setStart(null)}>Clear manual start ({ignition.join(", ")})</button>}
              </>}
            </section>
            <ScenarioEvidence key={JSON.stringify([id,scenario,checkpoint,mode,ignition])}
              endpoint={api+"/command/"+id+"/compare"} scenario={scenario} checkpoint={checkpoint}
              dataset={datasets[source]} mode={mode} ignition={ignition} base={base!} dispatch={dispatch} running={running}/>
            </>}
            <div className="workspace">
              <section>
                <div className="bar">
                  <h2>Live Wildfire Operations</h2>
                  <button aria-pressed={markers} onClick={() => setMarkers(!markers)}>
                    {markers ? "Hide unit labels" : "Show unit labels"}
                  </button>
                  <select
                    aria-label="Camera"
                    value={preset}
                    onChange={(e) => setPreset(e.target.value as CameraPreset)}
                  >
                    {["overview", "drone", "ground", "fire", "topdown"].map(
                      (c) => (
                        <option key={c}>{c}</option>
                      ),
                    )}
                  </select>
                  <label>
                    Elevation ×{height}
                    <input
                      aria-label="Elevation"
                      type="range"
                      min=".2"
                      max="3"
                      step=".1"
                      value={height}
                      onChange={(e) => setHeight(+e.target.value)}
                    />
                  </label>
                  <button
                    onClick={() => {
                      setPreset("overview");
                      choose(null);
                      setMarkers(true);
                      setFit(fit + 1);
                    }}
                  >
                    <Focus size={14} />
                    Fit Terrain
                  </button>
                </div>
                <p aria-live="polite">
                  {datasets[source]} · {scenario} · {typeof checkpoint === "number" ? checkpoint * 10 + " min" : checkpoint}
                  {" · "}{active == null ? "No fire observation" : active + " active cells"}
                </p>
                <WeatherStrip data={state.conditions}/>
                {live?.ignition_error && <p className="caution">{live.ignition_error}</p>}
                {live && <div className="bar">
                  <label>Forest layer
                    <select aria-label="Forest layer" value={layer} onChange={e=>setLayer(e.target.value as typeof layer)}>
                      <option value="vegetation">Vegetation</option>
                      <option value="propagation">Spread · {horizon} min</option>
                      <option value="ignition" disabled={!live.ignition_grid}>Ignition susceptibility</option>
                    </select>
                  </label>
                  {layer === "propagation" && <span>Amber marks cells reached in 1–3 of 3 runs.</span>}
                  {layer === "ignition" && <span>{ignitionPeak} · Relative susceptibility · no-lightning scenario, access derived from roads and settlements. No automatic ignition.</span>}
                </div>}
                <Section key={JSON.stringify([id, scenario, checkpoint])}>
                  {() => (
                    <>
                      <Forest
                        onDemand={!running}
                        staticGrids={layers ?? null}
                        fireGrid={state.fire}
                        onSelectCell={placing && !frozen ? (r,c)=>setStart([r,c]) : undefined}
                        weather={state.conditions?.speed != null ? {wind_speed_mps:state.conditions.speed,wind_direction_deg:state.conditions.direction ?? 0} : null}
                        riskGrid={layer === "propagation" ? forecast?.reach ?? null : layer === "ignition" ? live?.ignition_grid ?? null : null}
                        units={units}
                        activeLayer={layer}
                        riskOpacity={.92}
                        exaggeration={height}
                        visualTheme="realistic"
                        quality="high"
                        cameraPreset={preset}
                        resetSignal={fit}
                        selectedGeoUnit={region}
                        showBoundaries={markers && !placing}
                        secondaryGeoUnit={selectedEdge?.target}
                        connections={overlay ? selectedEdge ? [selectedEdge] : forecast?.edges : undefined}
                        selectedLink={selectedEdge && edgeId(selectedEdge)}
                        onSelectGeoUnit={choose}
                      />
                    </>
                  )}
                </Section>
                <p>
                  Scroll to zoom · Shift + scroll to tilt · Drag to rotate ·
                  Right-drag to pan
                </p>
              </section>
              <section id="regions">
                <Section>
                  {() => (
                    <CommandIntelligence
                      key={id + scenario + checkpoint + mode}
                      state={state}
                      selected={region}
                      choose={choose}
                      clearSelection={() => {
                        choose(null);
                        setPreset("overview");
                        setFit(value => value + 1);
                      }}
                      horizon={horizon}
                      changeHorizon={(h) => {
                        setHorizon(h);
                        setLink(null);
                      }}
                      overlay={overlay}
                      toggle={(show) => { toggle(show); if (!show) setLink(null); }}
                      link={selectedEdge ? edgeId(selectedEdge) : null}
                      pick={pick}
                      query={query}
                    />
                  )}
                </Section>
              </section>
            </div>
            <section id="resources">
              <h2>Firefighting Resources</h2>
              <Section>
                {() => (
                  <>
                    {!units.length ? (
                      <p>No resource locations supplied.</p>
                    ) : (
                      <div className="scroll">
                        <table>
                          <thead>
                            <tr>
                              {[
                                "Unit",
                                "Position",
                                "Target",
                                "Status",
                                "Capacity",
                                "Cooldown",
                                "Travel",
                                "Suppressed",
                              ].map((h) => (
                                <th key={h}>{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {units
                              .filter((u) => match(u.unit_id + " " + u.status))
                              .map((u) => (
                                <tr key={u.unit_id}>
                                  <td>R · {u.unit_id}</td>
                                  <td>
                                    {u.row}, {u.col}
                                  </td>
                                  <td>
                                    {u.assigned_geo_unit && (
                                      <button
                                        onClick={() =>
                                          choose(u.assigned_geo_unit!)
                                        }
                                      >
                                        {u.assigned_geo_unit}
                                      </button>
                                    )}{" "}
                                    {u.target?.join(", ") ?? "—"}{" "}
                                    {u.eta_min != null &&
                                      " · " + u.eta_min + " min"}
                                  </td>
                                  <td>{u.status}</td>
                                  <td>
                                    {u.litres != null
                                      ? u.litres + " L"
                                      : u.capacity + " cells"}
                                  </td>
                                  <td>
                                    {u.remaining_cooldown != null
                                      ? u.remaining_cooldown * 10 + " min"
                                      : "—"}
                                  </td>
                                  <td>
                                    {u.distance_travelled_cells != null
                                      ? Math.round(
                                          u.distance_travelled_cells * 100,
                                        ) + " m"
                                      : "—"}
                                  </td>
                                  <td>{u.suppressed_cells ?? "—"}</td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </>
                )}
              </Section>
            </section>
          </>
        )}
        </main>
      </div>
    </div>
  );
}
