// The command grid is 64 x 64, with four rows of four 16 x 16 regions.
export function unitFireStatus(
  fire: number[][] | null,
  unit: { unit_id: string; estimated_burning_cells: number; suppressed?: number } | undefined,
  incoming: boolean,
) {
  if (!unit || !fire) return { state: "unknown", label: "Unknown", detail: "Fire state unavailable" };

  const index = Number(unit.unit_id.slice(1)) - 1;
  const top = Math.floor(index / 4) * 16;
  const left = (index % 4) * 16;
  let inactive = 0;
  for (let r = top; r < top + 16; r++) {
    for (let c = left; c < left + 16; c++) {
      if (fire[r][c] === 2) inactive++;
    }
  }
  // Suppression and natural burnout both leave grid state 2.
  const suppressed = unit.suppressed ?? 0;
  const burned = Math.max(0, inactive - suppressed);
  const active = unit.estimated_burning_cells;
  // A single cell is 0.39% of a unit. Keep 255/256 below 100%.
  const percent = Math.round(burned * 1000 / 256) / 10;
  const coverage = percent + "% burned";
  const detail = [
    active ? active + " active" : "No active fire",
    burned === 256 ? "Fully burned (256/256 cells)" : burned ? burned + "/256 cells burned out (" + percent + "%)" : "",
    suppressed ? suppressed + " suppressed" : "",
    incoming ? "Incoming spread risk" : "",
  ].filter(Boolean).join(" · ");

  if (active) return { state: "fire", label: active + " active", percent, detail };
  if (burned) return { state: "burned", label: burned === 256 ? "Fully burned" : coverage, percent, detail };
  if (suppressed) return { state: "suppressed", label: "Suppressed", detail };
  if (incoming) return { state: "incoming", label: "Incoming", detail };
  return { state: "quiet", label: "No fire", detail: "No fire" };
}
