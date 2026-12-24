import React, { useState } from "react";
import { Flame, AlertTriangle, Trophy, Shield, CheckCircle2, Truck, Users, Navigation } from "lucide-react";

export interface RegionalUnit {
  unit_id: string;
  status: string;
  suppression_active: boolean;
  ignition_origin?: string | null;
  initial_burning_cell?: [number, number] | null;
  initial_ignition_time_min: number | null;
  active_burning_cells: number;
  active_fire_area_ha: number;
  cumulative_burned_area_ha: number;
  unburned_combustible_area_ha: number;
  mean_ignition_risk: number;
  max_ignition_risk: number;
  propagation_risk: number;
  projected_additional_burned_area_ha: number;
  threatened_assets: number;
  assigned_resources: string[];
  operational_priority: number;
  priority_breakdown: Record<string, number>;
  spread_direction: string | null;
  threatened_neighbors: string[];
  was_previously_predicted: boolean;
  potential_source_region: string | null;
  estimated_arrival_time_min: number | null;
}

export interface PropagationEdge {
  source: string;
  target: string;
  direction: string;
  spread_risk: number;
  estimated_arrival_min: number;
  relative_arrival_min: number;
  is_direct: boolean;
}

export interface RegionalIntelligenceData {
  units: RegionalUnit[];
  currently_ignited: RegionalUnit[];
  upcoming_ignition: RegionalUnit[];
  priority_ranking: RegionalUnit[];
  propagation_network: PropagationEdge[];
  recommendations: { unit: string; priority: number; action: string; reason: string }[];
  predictions: {
    prediction_id: string;
    prediction_time_min: number;
    target_unit: string;
    window_start_min: number;
    window_end_min: number;
    predicted_probability: number;
    source_unit: string | null;
    under_intervention: boolean;
    actual_ignition_time_min: number | null;
    outcome: string;
  }[];
  prediction_metrics: {
    overall: { total: number; evaluated: number; precision: number | null; recall?: number | null; false_alarm_rate: number | null; missed_ignition_rate?: number | null; brier_score: number | null; mean_arrival_error_min?: number | null };
    no_intervention: { total: number; evaluated: number; precision: number | null; recall?: number | null; false_alarm_rate: number | null; missed_ignition_rate?: number | null; brier_score: number | null; mean_arrival_error_min?: number | null };
    under_intervention: { total: number; evaluated: number; precision: number | null; recall?: number | null; false_alarm_rate: number | null; missed_ignition_rate?: number | null; brier_score: number | null; mean_arrival_error_min?: number | null };
  };
  events: { time_min: number; type: string; unit: string; message: string }[];
  forecast_metadata?: {
    methodology: string;
    horizon_min: number;
    n_runs: number;
    execution_time_ms: number;
    cached: boolean;
  };
}

export interface ExecutedAgent {
  unit_id: string;
  unit_type: string;
  row: number;
  col: number;
  status: string;
  capacity: number;
  target_row?: number | null;
  target_col?: number | null;
}

interface Props {
  data: RegionalIntelligenceData | null;
  agents?: ExecutedAgent[];
  onSelectUnit: (unitId: string) => void;
  showNetworkOverlay: boolean;
  onToggleNetworkOverlay: () => void;
}

const secStyle = (accent: string): React.CSSProperties => ({
  background: "#1C1C1E",
  border: "1px solid #353539",
  borderLeft: `3px solid ${accent}`,
  borderRadius: 6,
  padding: "8px 10px",
});

const thStyle: React.CSSProperties = {
  textAlign: "left",
  fontSize: "11px",
  color: "#A1A1AA",
  fontWeight: 500,
  paddingBottom: 3,
  borderBottom: "1px solid #2A2A2E",
};

const tdStyle: React.CSSProperties = {
  fontSize: "12px",
  padding: "3px 0",
  borderBottom: "1px solid #222226",
};

const AgentIcon: React.FC<{ type: string }> = ({ type }) => {
  const t = type.toLowerCase();
  if (t.includes("heli")) return <Navigation size={11} color="#22D3EE" />;
  if (t.includes("engine") || t.includes("truck")) return <Truck size={11} color="#22D3EE" />;
  return <Users size={11} color="#22D3EE" />;
};

export const RegionalIntelligencePanel: React.FC<Props> = ({
  data,
  agents = [],
  onSelectUnit,
  showNetworkOverlay,
  onToggleNetworkOverlay,
}) => {
  const [showAllIgnited, setShowAllIgnited] = useState(false);
  const [showAllUpcoming, setShowAllUpcoming] = useState(false);

  if (!data) {
    return (
      <div style={{ padding: 12, color: "#A1A1AA", fontSize: "12px" }}>
        Initialize or step the simulation to compute U1–U16 regional intelligence.
      </div>
    );
  }

  const ignitedRows = showAllIgnited ? data.currently_ignited : data.currently_ignited.slice(0, 3);
  const upcomingRows = showAllUpcoming ? data.upcoming_ignition : data.upcoming_ignition.slice(0, 3);
  const ignitedRanking = data.priority_ranking.filter((u) => u.status === "Currently Ignited").slice(0, 3);
  const preventiveTop = data.priority_ranking.find((u) => u.status !== "Currently Ignited" && u.operational_priority > 0);
  const maxPrio = Math.max(1, ...ignitedRanking.map((u) => u.operational_priority));

  const availCount = agents.filter((a) => a.status === "available").length;
  const deployedCount = agents.filter((a) => a.status !== "available" && a.status !== "cooldown" && a.capacity > 0).length;
  const cooldownCount = agents.filter((a) => a.status === "cooldown").length;
  const exhaustedCount = agents.filter((a) => a.capacity <= 0).length;

  const evalCount = data.prediction_metrics.overall.evaluated;
  const correctCount = data.predictions.filter((p) => ["Correct prediction", "Early prediction", "Late prediction"].includes(p.outcome)).length;
  const falseAlarmCount = data.predictions.filter((p) => p.outcome === "False alarm").length;
  const missedCount = data.predictions.filter((p) => p.outcome === "Missed ignition").length;
  const pendingCount = data.predictions.filter((p) => p.outcome === "Pending evaluation").length;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 7, color: "#FAFAFA" }}>
      {/* Compact Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", paddingBottom: 4, borderBottom: "1px solid #353539" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#10B981" }} />
          <span style={{ fontSize: "12px", fontWeight: 700, letterSpacing: "0.04em" }}>REGIONAL WILDFIRE INTELLIGENCE</span>
          <span style={{ fontSize: "10px", color: "#A1A1AA" }}>16 Regions · {data.forecast_metadata?.horizon_min ?? 60}m</span>
        </div>
        <button className="btn-sm" onClick={onToggleNetworkOverlay} title={data.forecast_metadata?.methodology ?? "Monte Carlo Physics Ensemble"}>
          {showNetworkOverlay ? "Hide Net" : "Show Net"}
        </button>
      </div>

      {/* 1. Currently Ignited Units */}
      <div style={secStyle("#F43F5E")}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "13px", fontWeight: 600, color: "#F43F5E" }}>
            <Flame size={13} /> Currently Ignited ({data.currently_ignited.length})
          </span>
          {data.currently_ignited.length > 3 && (
            <button className="btn-sm" onClick={() => setShowAllIgnited((v) => !v)}>{showAllIgnited ? "Less" : "View All"}</button>
          )}
        </div>
        {ignitedRows.length === 0 ? (
          <div style={{ fontSize: "12px", color: "#A1A1AA" }}>No active burning regions.</div>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                <th style={thStyle}>Region</th>
                <th style={thStyle}>Active</th>
                <th style={thStyle}>Proj+</th>
                <th style={{ ...thStyle, textAlign: "right" }}>Priority</th>
              </tr>
            </thead>
            <tbody>
              {ignitedRows.map((u) => (
                <tr key={u.unit_id} onClick={() => onSelectUnit(u.unit_id)} style={{ cursor: "pointer" }}>
                  <td style={{ ...tdStyle, fontWeight: 600, color: "#FDA4AF" }}>{u.unit_id}</td>
                  <td style={tdStyle}>{u.active_fire_area_ha} ha</td>
                  <td style={tdStyle}>+{u.projected_additional_burned_area_ha} ha</td>
                  <td style={{ ...tdStyle, textAlign: "right", fontWeight: 600 }}>{u.operational_priority.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* 2. Upcoming Ignition Units */}
      <div style={secStyle("#F97316")}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "13px", fontWeight: 600, color: "#F97316" }}>
            <AlertTriangle size={13} /> Upcoming Ignition ({data.upcoming_ignition.length})
          </span>
          {data.upcoming_ignition.length > 3 && (
            <button className="btn-sm" onClick={() => setShowAllUpcoming((v) => !v)}>{showAllUpcoming ? "Less" : "View All"}</button>
          )}
        </div>
        {upcomingRows.length === 0 ? (
          <div style={{ fontSize: "12px", color: "#A1A1AA" }}>No threatened unignited regions.</div>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                <th style={thStyle}>Region</th>
                <th style={thStyle}>Spread Risk</th>
                <th style={thStyle}>ETA</th>
                <th style={{ ...thStyle, textAlign: "right" }}>Proj Area</th>
              </tr>
            </thead>
            <tbody>
              {upcomingRows.map((u) => (
                <tr key={u.unit_id} onClick={() => onSelectUnit(u.unit_id)} style={{ cursor: "pointer" }}>
                  <td style={{ ...tdStyle, fontWeight: 600, color: "#FDBA74" }}>{u.unit_id}</td>
                  <td style={{ ...tdStyle, color: "#F97316" }}>{(u.propagation_risk * 100).toFixed(0)}%</td>
                  <td style={tdStyle}>{u.estimated_arrival_time_min != null ? `${u.estimated_arrival_time_min}m` : "—"}</td>
                  <td style={{ ...tdStyle, textAlign: "right" }}>{u.projected_additional_burned_area_ha} ha</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* 3. Regional Threat Priority Ranking */}
      <div style={secStyle("#FBBF24")}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "13px", fontWeight: 600, color: "#FBBF24" }}>
            <Trophy size={13} /> Regional Threat Priority
          </span>
          {preventiveTop && (
            <span style={{ fontSize: "11px", color: "#A1A1AA" }}>Prev: {preventiveTop.unit_id} ({preventiveTop.operational_priority.toFixed(1)})</span>
          )}
        </div>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <tbody>
            {ignitedRanking.map((u, idx) => (
              <tr key={u.unit_id} onClick={() => onSelectUnit(u.unit_id)} style={{ cursor: "pointer" }}>
                <td style={{ ...tdStyle, width: 26, color: idx === 0 ? "#FBBF24" : "#A1A1AA", fontWeight: 700 }}>#{idx + 1}</td>
                <td style={{ ...tdStyle, width: 42, fontWeight: 600 }}>{u.unit_id}</td>
                <td style={{ ...tdStyle, width: 48, color: "#FBBF24", fontWeight: 600 }}>{u.operational_priority.toFixed(1)}</td>
                <td style={tdStyle}>
                  <div style={{ height: 4, background: "#2A2A2E", borderRadius: 999, overflow: "hidden" }}>
                    <div style={{ height: "100%", width: `${(u.operational_priority / maxPrio) * 100}%`, background: "#FBBF24" }} />
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* 4. Resource Optimization & Agent Deployment (2x3 Grid) */}
      <div style={secStyle("#22D3EE")}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 5 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "13px", fontWeight: 600, color: "#22D3EE" }}>
            <Shield size={13} /> Resource Deployment
          </span>
          <span style={{ fontSize: "11px", color: "#A1A1AA" }}>
            Avail {availCount} · Dep {deployedCount} · Cool {cooldownCount} · Exh {exhaustedCount}
          </span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
          {agents.slice(0, 6).map((ag) => {
            const tr = ag.target_row ?? ag.row;
            const tc = ag.target_col ?? ag.col;
            const uid = `U${Math.floor(tr / 16) * 4 + Math.floor(tc / 16) + 1}`;
            return (
              <div
                key={ag.unit_id}
                onClick={() => onSelectUnit(uid)}
                style={{ background: "#101010", border: "1px solid #2A2A2E", borderRadius: 5, padding: "4px 7px", cursor: "pointer", fontSize: "11px" }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span style={{ display: "flex", alignItems: "center", gap: 4, color: "#A5F3FC" }}>
                    <AgentIcon type={ag.unit_type} /> {ag.unit_id}
                  </span>
                  <span style={{ color: "#FAFAFA" }}>{uid}</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", color: "#A1A1AA", fontSize: "10px", marginTop: 2 }}>
                  <span>{ag.status}</span>
                  <span>{ag.capacity > 1 ? `${Math.round(ag.capacity)} L` : `${Math.round(ag.capacity * 100)}%`}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* 5. Previous Prediction Performance */}
      <div style={secStyle("#10B981")}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "13px", fontWeight: 600, color: "#10B981" }}>
            <CheckCircle2 size={13} /> Prediction Performance
          </span>
          <span style={{ fontSize: "11px", color: "#A1A1AA" }}>{evalCount === 0 ? "Pending Evaluation" : `${evalCount} evaluated`}</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 4, fontSize: "11px", color: "#D4D4D8" }}>
          <span>Correct: {correctCount}</span>
          <span>False: {falseAlarmCount}</span>
          <span>Missed: {missedCount}</span>
          <span>Pending: {pendingCount}</span>
          <span>Prec: {data.prediction_metrics.overall.precision ?? "N/A"}</span>
          <span>Rec: {data.prediction_metrics.overall.recall ?? "N/A"}</span>
        </div>
      </div>
    </div>
  );
};
