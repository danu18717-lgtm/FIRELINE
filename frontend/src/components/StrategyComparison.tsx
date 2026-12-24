import React, { useMemo, useState } from "react";
import benchmarkData from "../data/comprehensive_benchmark_60runs.json";

interface BenchmarkRow {
  event_id: string;
  scenario_id: string;
  strategy: string;
  seed: number;
  is_dev_case: boolean;
  burned_area_ha: number;
  active_fire_cells: number;
  containment_time_minutes: number | null;
  travel_m: number;
  ml_inference_calls: number;
  latency_ms: number;
}

const STRAT_LABELS: Record<string, string> = {
  none: "No Intervention",
  baseline: "Reactive Baseline",
  optimised: "Predictive-Only",
  hybrid: "Baseline-Enhanced Hybrid",
};

const STRAT_COLORS: Record<string, string> = {
  none: "#71717a",
  baseline: "#10b981",
  optimised: "#a78bfa",
  hybrid: "#f59e0b",
};

export const StrategyComparison: React.FC = () => {
  const rows = ((benchmarkData as any).runs ?? benchmarkData) as BenchmarkRow[];
  const [eventFilter, setEventFilter] = useState<string>("ALL");
  const [heldOutOnly, setHeldOutOnly] = useState<boolean>(false);

  const filtered = useMemo(() => {
    return rows.filter((r) => {
      if (eventFilter !== "ALL" && r.event_id !== eventFilter) return false;
      if (heldOutOnly && r.is_dev_case) return false;
      return true;
    });
  }, [rows, eventFilter, heldOutOnly]);

  const summary = useMemo(() => {
    const strats = ["none", "baseline", "optimised", "hybrid"];
    const noneMean =
      filtered.filter((r) => r.strategy === "none").reduce((s, r) => s + r.burned_area_ha, 0) /
      Math.max(1, filtered.filter((r) => r.strategy === "none").length);

    return strats.map((st) => {
      const sub = filtered.filter((r) => r.strategy === st);
      const areas = sub.map((r) => r.burned_area_ha).sort((a, b) => a - b);
      const mean = areas.reduce((s, v) => s + v, 0) / Math.max(1, areas.length);
      const mid = Math.floor(areas.length / 2);
      const median =
        areas.length === 0
          ? 0
          : areas.length % 2 !== 0
          ? areas[mid]
          : (areas[mid - 1] + areas[mid]) / 2;
      const variance =
        areas.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, areas.length);
      const std = Math.sqrt(variance);
      const travelMean = sub.reduce((s, r) => s + r.travel_m, 0) / Math.max(1, sub.length);
      const mlMean = sub.reduce((s, r) => s + r.ml_inference_calls, 0) / Math.max(1, sub.length);
      const pctVsNone = noneMean > 0 ? ((noneMean - mean) / noneMean) * 100 : 0;
      return { st, count: sub.length, mean, median, std, travelMean, mlMean, pctVsNone };
    });
  }, [filtered]);

  const maxMean = Math.max(...summary.map((s) => s.mean), 1);

  const downloadFile = (content: string, filename: string, type: string) => {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportCsv = () => {
    if (filtered.length === 0) return;
    const keys = Object.keys(filtered[0]);
    const lines = [
      keys.join(","),
      ...filtered.map((r) => keys.map((k) => String((r as unknown as Record<string, unknown>)[k])).join(",")),
    ];
    downloadFile(lines.join("\n"), "fireline_benchmark_60runs.csv", "text/csv");
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="kpi-grid-5">
        <div className="kpi-card"><div className="kpi-top"><span>Total Runs</span></div><div className="kpi-val">{filtered.length}</div><div className="kpi-sub">60-run suite</div></div>
        <div className="kpi-card"><div className="kpi-top"><span>Wildfire Events</span></div><div className="kpi-val">3</div><div className="kpi-sub">E001, E020, E040</div></div>
        <div className="kpi-card"><div className="kpi-top"><span>Random Seeds</span></div><div className="kpi-val">5</div><div className="kpi-sub">101–105 paired</div></div>
        <div className="kpi-card"><div className="kpi-top"><span>Best Mean</span></div><div className="kpi-val" style={{ color: "#10b981" }}>Baseline</div><div className="kpi-sub">821.40 ha (all 15)</div></div>
        <div className="kpi-card"><div className="kpi-top"><span>Best Median</span></div><div className="kpi-val" style={{ color: "#f59e0b" }}>Hybrid</div><div className="kpi-sub">804.00 ha (all 15)</div></div>
      </div>

      <div className="panel-card">
        <div className="panel-header">
          <h2>60-Run Strategy Comparison ({heldOutOnly ? "Held-Out Only" : "All Runs"})</h2>
          <div className="compact-toolbar" style={{ marginBottom: 0 }}>
            <select value={eventFilter} onChange={(e) => setEventFilter(e.target.value)}>
              <option value="ALL">All Events</option>
              <option value="E001">E001 (S1)</option>
              <option value="E020">E020 (S5)</option>
              <option value="E040">E040 (S2)</option>
            </select>
            <button className="btn-sm" onClick={() => setHeldOutOnly((v) => !v)}>
              {heldOutOnly ? "Showing Held-Out" : "Include Dev Case (E040 s104)"}
            </button>
            <button className="btn-sm" onClick={exportCsv}>Export CSV</button>
            <button
              className="btn-sm"
              onClick={() => downloadFile(JSON.stringify(filtered, null, 2), "fireline_benchmark.json", "application/json")}
            >
              Export JSON
            </button>
          </div>
        </div>

        <table className="risk-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Mean (ha)</th>
              <th>Median (ha)</th>
              <th>Std Dev</th>
              <th>vs None</th>
              <th>Mean Travel (m)</th>
              <th>ML Calls</th>
            </tr>
          </thead>
          <tbody>
            {summary.map((s) => (
              <tr key={s.st}>
                <td style={{ color: STRAT_COLORS[s.st], fontWeight: 600 }}>{STRAT_LABELS[s.st]}</td>
                <td>{s.mean.toFixed(2)}</td>
                <td>{s.median.toFixed(2)}</td>
                <td>{s.std.toFixed(2)}</td>
                <td>{s.st === "none" ? "—" : `${s.pctVsNone >= 0 ? "-" : "+"}${Math.abs(s.pctVsNone).toFixed(1)}%`}</td>
                <td>{Math.round(s.travelMean).toLocaleString()}</td>
                <td>{Math.round(s.mlMean)}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 6 }}>
          {summary.map((s) => (
            <div key={`bar-${s.st}`} style={{ display: "flex", alignItems: "center", gap: 10, fontSize: "0.78rem" }}>
              <span style={{ width: 165, color: "#a1a1aa" }}>{STRAT_LABELS[s.st]}</span>
              <div style={{ flex: 1, background: "#1e293b", height: 12, borderRadius: 4, overflow: "hidden" }}>
                <div style={{ width: `${(s.mean / maxMean) * 100}%`, background: STRAT_COLORS[s.st], height: "100%" }} />
              </div>
              <span style={{ width: 70, textAlign: "right" }}>{s.mean.toFixed(1)} ha</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
