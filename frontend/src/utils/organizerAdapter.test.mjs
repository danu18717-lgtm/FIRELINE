import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { stripTypeScriptTypes } from "node:module";

const adapterPath = path.resolve("src/utils/organizerAdapter.ts");
const tsCode = fs.readFileSync(adapterPath, "utf8");
const jsCode = stripTypeScriptTypes(tsCode);
const tmpPath = path.resolve("src/utils/.organizerAdapter.tmp.mjs");
fs.writeFileSync(tmpPath, jsCode, "utf8");
const { normalizeRegionalIntelligence, normalizeOrganizerResources } = await import(
  `file://${tmpPath.replace(/\\/g, "/")}`
);
fs.unlinkSync(tmpPath);

const SAMPLE_ORGANIZER_RI = {
  scenario_id: "CAL01",
  cutoff_step: 30,
  forecast_mode: "physics_only",
  agg_method: "noisy_or",
  ranked_units: [
    {
      unit_id: "U7",
      estimated_burning_cells: 20,
      observed_cells: 65,
      unknown_cells: 191,
      observation_coverage: 0.2539,
      predicted_new_30m: 64.0,
      predicted_new_60m: 124.67,
      vulnerability_score: 0.5089,
      threat_score: 294.96,
      threat_category: "Critical",
      target_cell: [24, 40],
      priority_rank: 1,
    },
    {
      unit_id: "U1",
      estimated_burning_cells: 0,
      observed_cells: 100,
      unknown_cells: 156,
      observation_coverage: 0.39,
      predicted_new_30m: 5.0,
      predicted_new_60m: 12.0,
      vulnerability_score: 0.2,
      threat_score: 20.0,
      threat_category: "Moderate",
      target_cell: null,
      priority_rank: 2,
    },
  ],
};

test("normalizeRegionalIntelligence maps organizer ranked_units to RegionalIntelligenceData", () => {
  const res = normalizeRegionalIntelligence(SAMPLE_ORGANIZER_RI);
  assert.ok(res);
  assert.equal(res.units.length, 2);
  assert.equal(res.currently_ignited.length, 1);
  assert.equal(res.currently_ignited[0].unit_id, "U7");
  assert.equal(res.currently_ignited[0].active_burning_cells, 20);
  assert.equal(res.upcoming_ignition.length, 1);
  assert.equal(res.upcoming_ignition[0].unit_id, "U1");
  assert.equal(res.priority_ranking.length, 2);
  assert.deepEqual(res.propagation_network, []);
  assert.deepEqual(res.predictions, []);
  assert.equal(res.prediction_metrics.overall.total, 0);
});

test("normalizeOrganizerResources maps organizer resources safely", () => {
  const res = normalizeOrganizerResources([
    { unit_id: "R1", status: "Travelling", row: 10, col: 12, remaining_capacity_cells: 14 },
  ]);
  assert.equal(res.length, 1);
  assert.equal(res[0].unit_id, "R1");
  assert.equal(res[0].capacity, 14);
  assert.deepEqual(normalizeOrganizerResources(undefined), []);
});
