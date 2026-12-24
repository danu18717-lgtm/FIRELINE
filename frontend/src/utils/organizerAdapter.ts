import type { RegionalIntelligenceData, RegionalUnit } from "../components/RegionalIntelligencePanel";

export interface OrganizerRankedUnit {
  unit_id: string;
  estimated_burning_cells?: number;
  observed_cells?: number;
  unknown_cells?: number;
  observation_coverage?: number;
  predicted_new_30m?: number;
  predicted_new_60m?: number;
  vulnerability_score?: number;
  threat_score?: number;
  threat_category?: string;
  target_cell?: [number, number] | null;
  priority_rank?: number;
}

export interface OrganizerRegionalIntelligenceRaw {
  scenario_id?: string;
  cutoff_step?: number;
  forecast_mode?: string;
  agg_method?: string;
  ranked_units?: OrganizerRankedUnit[];
}

const EMPTY_METRIC_BUCKET = {
  total: 0,
  evaluated: 0,
  precision: null,
  recall: null,
  false_alarm_rate: null,
  missed_ignition_rate: null,
  brier_score: null,
  mean_arrival_error_min: null,
};

/**
 * Normalize backend organizer regional_intelligence (ranked_units schema)
 * or pass through synthetic RegionalIntelligenceData unchanged.
 */
export function normalizeRegionalIntelligence(
  raw: OrganizerRegionalIntelligenceRaw | RegionalIntelligenceData | null | undefined,
  _resources: Array<{ unit_id: string; row?: number; col?: number }> = []
): RegionalIntelligenceData | null {
  if (!raw) return null;

  // Already in synthetic RegionalIntelligenceData shape
  if ("currently_ignited" in raw && Array.isArray(raw.currently_ignited)) {
    return raw as RegionalIntelligenceData;
  }

  const orgRaw = raw as OrganizerRegionalIntelligenceRaw;
  const ranked = Array.isArray(orgRaw.ranked_units) ? orgRaw.ranked_units : [];

  const units: RegionalUnit[] = ranked.map((u) => {
    const burning = Number(u.estimated_burning_cells ?? 0);
    const pred60 = Number(u.predicted_new_60m ?? 0);
    const vuln = Number(u.vulnerability_score ?? 0);
    const threat = Number(u.threat_score ?? 0);

    return {
      unit_id: u.unit_id,
      status: burning > 0 ? "Active Fire" : pred60 > 0 ? "Threatened" : "Unburned",
      suppression_active: false,
      ignition_origin: burning > 0 ? "thermal_reconstruction" : null,
      initial_burning_cell: u.target_cell ?? null,
      initial_ignition_time_min: null,
      active_burning_cells: burning,
      active_fire_area_ha: burning,
      cumulative_burned_area_ha: burning,
      unburned_combustible_area_ha: Math.max(0, 256 - burning),
      mean_ignition_risk: vuln,
      max_ignition_risk: vuln,
      propagation_risk: Math.min(1, pred60 / 256),
      projected_additional_burned_area_ha: pred60,
      threatened_assets: Math.round(vuln * 100),
      assigned_resources: [],
      operational_priority: threat,
      priority_breakdown: {
        threat_score: threat,
        predicted_new_60m: pred60,
        vulnerability_score: vuln,
      },
      spread_direction: null,
      threatened_neighbors: [],
      was_previously_predicted: false,
      potential_source_region: null,
      estimated_arrival_time_min: null,
    };
  });

  const currently_ignited = units
    .filter((u) => u.active_burning_cells > 0)
    .sort((a, b) => b.operational_priority - a.operational_priority);

  const upcoming_ignition = units
    .filter((u) => u.active_burning_cells === 0 && u.projected_additional_burned_area_ha > 0)
    .sort((a, b) => b.operational_priority - a.operational_priority);

  const priority_ranking = [...units].sort((a, b) => b.operational_priority - a.operational_priority);

  return {
    units,
    currently_ignited,
    upcoming_ignition,
    priority_ranking,
    propagation_network: [],
    recommendations: [],
    predictions: [],
    prediction_metrics: {
      overall: { ...EMPTY_METRIC_BUCKET },
      no_intervention: { ...EMPTY_METRIC_BUCKET },
      under_intervention: { ...EMPTY_METRIC_BUCKET },
    },
    events: [],
    forecast_metadata: {
      methodology: `${orgRaw.forecast_mode ?? "physics_only"} (${orgRaw.agg_method ?? "noisy_or"})`,
      horizon_min: 60,
      n_runs: 3,
      execution_time_ms: 0,
      cached: false,
    },
  };
}

export function normalizeOrganizerResources(
  resources: Array<{
    unit_id: string;
    status?: string;
    row?: number;
    col?: number;
    remaining_capacity_cells?: number;
  }> | null | undefined
) {
  if (!Array.isArray(resources)) return [];
  return resources.map((r) => ({
    unit_id: r.unit_id,
    unit_type: "Organizer Unit",
    row: Number(r.row ?? 0),
    col: Number(r.col ?? 0),
    capacity: Number(r.remaining_capacity_cells ?? 0),
    status: r.status ?? "Available",
  }));
}
