import { useEffect, useRef, useState } from "react";
import type { Snapshot } from "../Command";
import "./scenarioEvidence.css";

export type Conditions = {
  source: string; age_min: number | null; speed: number | null; direction: number | null;
  temperature: number | null; humidity: number | null; dead: number | null; moisture: number | null;
};

const value = (n: number | null, suffix: string) => n == null ? "—" : n + suffix;
export function WeatherStrip({data: w}: {data: Conditions}) {
  if (!w) return null;
  return <div className="weather-strip">
    <strong>{w.source === "Stations" ? "Station weather" : w.source === "Scenario" ? "Scenario weather" : "Terrain inputs"}</strong>
    <span>Wind {value(w.speed," m/s")}{w.direction != null && " from " + w.direction + "°"}</span>
    <span>Air {value(w.temperature," °C")}</span><span>Humidity {value(w.humidity,"%")}</span>
    <span>Fuel moisture {value(w.moisture,"%")}</span>
    <span className={w.age_min ? "caution" : ""}>{w.age_min == null ? "No weather feed" : w.age_min ? "Held · mean age " + w.age_min + " min" : "Current readings"}</span>
  </div>;
}

const methods: Record<string,string> = {
  none:"No dispatch", nearest_greedy:"Nearest", priority_greedy:"Priority",
  improved_optimized:"Optimized", frontline:"Frontline",
};
type Trial = {
  strategy:string; seed:number; affected:number; active:number; burned_out:number;
  contained:number|null; travel_m:number; suppressed:number; capacity:number; series:number[];
};
type Props = {
  endpoint:string; scenario:string; checkpoint:string|number; mode:string; dataset:string;
  ignition:number[]|null; base:Snapshot; dispatch:boolean; running:boolean;
};
const mean = (a:number[]) => a.reduce((sum,n) => sum+n,0)/a.length;
const colors = ["#ff897e","#73ddbb","#d9a6ff","#7ebfff","#ffd16a"];

export function ScenarioEvidence({endpoint, scenario, checkpoint, mode, dataset, ignition, base, dispatch, running}: Props) {
  const [runs, setRuns] = useState<Trial[]>([]);
  const [steps,setSteps] = useState(6);
  const [seeds,setSeeds] = useState(1);
  const [progress,setProgress] = useState("");
  const [error,setError] = useState("");
  const abort = useRef<AbortController|null>(null);
  useEffect(() => () => abort.current?.abort(), []);
  async function compare() {
    const controller = new AbortController();
    abort.current = controller;
    setRuns([]); setError("");
    try {
      for (let i=0; i<seeds; i++) {
        setProgress("Running five strategies · seed " + (i+1) + " of " + seeds);
        const response = await fetch(endpoint, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({scenario,checkpoint,mode,ignition,steps,seed:42+i}),
          signal: controller.signal,
        });
        const batch = await response.json();
        if (!response.ok) throw Error(batch.detail ?? "Comparison failed");
        setRuns(prev => [...prev,...batch]);
      }
    } catch (e) {
      setError(controller.signal.aborted ? "Stopped. The current seed may finish on the server." : String(e));
    } finally { setProgress(""); abort.current = null; }
  }
  const rows = runs.length ? Object.keys(methods).map(key => {
    const group = runs.filter(r=>r.strategy===key);
    const times = group.flatMap(r=>r.contained == null ? [] : [r.contained]);
    return {key, n:group.length, area:mean(group.map(r=>r.affected)), active:mean(group.map(r=>r.active)),
      burned:mean(group.map(r=>r.burned_out)), capacity:mean(group.map(r=>r.capacity)),
      travel:mean(group.map(r=>r.travel_m))/1000, successes:times.length,
      minutes:times.length ? mean(times).toFixed(1) : "—",
      series:group[0].series.map((_,i)=>mean(group.map(r=>r.series[i])))};
  }) : [];
  const [relative,setRelative] = useState(false);
  const lines = rows.map(row=>row.series.map((v,i)=>relative ? rows[0].series[i]-v : v));
  const maxArea = Math.max(1,...lines.flat());
  const minArea = Math.min(0,...lines.flat());
  const coincident = rows.length > 0 && new Set(lines.map(x=>x.join(","))).size === 1;
  const csv = ["scenario,checkpoint,engine,seed,strategy,minute,affected_ha,final_burned_out_ha,final_active_ha,contained_min,travel_m,capacity_cells,suppressed_cells",
    ...runs.flatMap(r=>r.series.map((a,i)=>[scenario,checkpoint,mode,r.seed,r.strategy,i*10,a,r.burned_out,r.active,r.contained,r.travel_m,r.capacity,r.suppressed]
      .map(v=>typeof v==="string" ? '"' + v.replace(/^[=+@-]/,"'$&").replaceAll('"','""') + '"' : v).join(",")))].join("\n");
  return <div className="evidence">
    <details>
      <summary>Compare strategies <span> · Same checkpoint, weather and random seeds</span></summary>
      <p>{dataset} · {scenario} · {checkpoint} · {mode || "No prediction engine"}. Runs restart from the selected checkpoint and leave your live simulation unchanged.</p>
      {!dispatch ? <p className="caution">Comparison requires a prediction engine and crews with cell-based capacity.</p> :
      <div className="bar">
        <label>Duration<select aria-label="Duration" disabled={!!progress} value={steps} onChange={e=>{setSteps(+e.target.value);setRuns([])}}>
          {[3,6,18,36,72].map(n=><option key={n} value={n}>{n*10} min</option>)}</select></label>
        <label>Paired seeds<select aria-label="Paired seeds" disabled={!!progress} value={seeds} onChange={e=>{setSeeds(+e.target.value);setRuns([])}}>
          {[1,3,5,10].map(n=><option key={n}>{n}</option>)}</select></label>
        <button className="primary" disabled={!!progress || running} onClick={compare}>Run comparison</button>
        {progress && <button onClick={()=>abort.current?.abort()}>Stop</button>}
        <span role="status">{progress || (running ? "Pause before starting a comparison." : "Longer runs may take several minutes.")}</span>
      </div>}
      {error && <p className="caution">{error}</p>}
      {rows.length>0 && <>
        <div className="evidence-heading"><strong>{relative ? "Mean hectares saved" : "Mean affected area"} · {rows[0].n} of {seeds} paired seeds</strong>
          <button type="button" onClick={()=>setRelative(!relative)}>{relative ? "Show affected area" : "Show difference from No dispatch"}</button>
          <a download="fireline-comparison.csv" href={"data:text/csv;charset=utf-8,"+encodeURIComponent(csv)}>Download CSV</a></div>
        {coincident && <p className="caution">All five area curves overlap for this window. Compare travel and capacity below.</p>}
        <svg className="curve" viewBox="0 0 720 135" role="img" aria-label={relative ? "Hectares saved over time by strategy" : "Mean affected hectares over time by strategy"}>
          {[0,.5,1].map(f=><g key={f}><path d={"M48 "+(112-f*98)+"H708"} stroke="#39424b"/>
            <text x="1" y={116-f*98}>{Number((minArea+(maxArea-minArea)*f).toFixed(1))}</text>
            <text textAnchor="middle" x={48+650*f} y="132">{steps*10*f}m</text></g>)}
          {rows.map((row,j)=><polyline key={row.key} stroke={colors[j]} strokeWidth="2" fill="none"
            points={lines[j].map((v,i)=>(48+650*i/steps)+","+(112-98*(v-minArea)/(maxArea-minArea))).join(" ")} />)}
        </svg>
        <div className="evidence-table"><table><thead><tr>{["Strategy","Affected ha","Saved ha (%)","Burned out ha","Active ha","Contained","Zero fire (min)","Travel km","Capacity used"].map(t=><th key={t}>{t}</th>)}</tr></thead>
          <tbody>{rows.map((row,j)=><tr key={row.key}><td style={{color:colors[j]}}>{methods[row.key]}</td>
            <td>{row.area.toFixed(1)}</td><td>{j && rows[0].area ? (rows[0].area-row.area).toFixed(1) + " (" + (100*(rows[0].area-row.area)/rows[0].area).toFixed(1) + "%)" : "—"}</td>
            <td>{row.burned.toFixed(1)}</td><td>{row.active.toFixed(1)}</td><td>{row.successes}/{row.n}</td>
            <td>{row.minutes}</td><td>{row.travel.toFixed(2)}</td><td>{row.capacity.toFixed(1)} cells</td></tr>)}</tbody></table></div>
        <p>Saved area is relative to No dispatch. One unit of capacity suppresses one active cell. Negative means more area affected. Time to zero active cells includes natural burnout and averages only runs reaching zero. A dash means fire remained active at the cutoff. A single seed is illustrative.</p>
      </>}
    </details>
    <details><summary>Model validation & assumptions</summary>
      <p>Held-out propagation tests · ignition validation on its own training domain. Scores do not measure end-to-end containment. Adaptive F1 uses a 0.30 threshold.</p>
      <div className="evidence-table"><table><thead><tr><th>Model</th><th>ROC AUC</th><th>Average precision</th><th>F1</th><th>Brier ↓</th></tr></thead>
        <tbody>{Object.entries(base.validation ?? {}).map(([name,metrics])=><tr key={name}><td>{name.replaceAll("_"," ")}</td>{metrics.map((v,i)=><td key={i}>{v?.toFixed(4) ?? "—"}</td>)}</tr>)}</tbody></table></div>
      <p>Frontline matches crews to reachable burning cells using travel time, capacity, regional priority and forecast growth in neighboring cells. Prevention remains advisory. Forecasts hold current weather for each forecast window. Live steps replay available weather. Scenario moisture uses 60% dead fuel and 40% base moisture when both exist.</p>
    </details>
  </div>;
}
