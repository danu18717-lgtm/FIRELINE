import { unitFireStatus } from "../utils/unitFireStatus";
import { useRef, useState } from "react";
import { Flame, RadioTower, Network, ListOrdered, Truck, X } from "lucide-react";
import type { Snapshot, Resource } from "../Command";
import "./intelligence.css";

export type Spread = {
  target: string;
  hits: number;
  expected: number;
  first_min: number;
  factors: Partial<Record<"wind" | "slope" | "fuel" | "moisture", number>>;
};
export type Edge = Spread & { source: string; paths: string[][]; witness: number[][] };
export type Forecast = {
  active: string[];
  runs: number;
  horizons: Record<string, { reach: number[][]; incoming: Record<string,string[]>; outgoing: Record<string,string[]>; upcoming: string[]; edges: Edge[]; units: Record<string, Spread> }>;
};
export type Advice = {
  zone: string;
  target: number[];
  eta_min: number;
  intervention: string;
};
export const edgeId = (e: Edge) => e.source + "-" + e.target;

function factors(s: Spread) {
  const f = s.factors;
  return (
    [
      f.wind != null && "Wind along spread " + f.wind + " m/s",
      f.slope != null && "Slope " + f.slope + "°",
      f.fuel != null && "Fuel " + f.fuel,
      f.moisture != null && "Moisture " + f.moisture,
    ]
      .filter(Boolean)
      .join(" · ") || "Environmental factors unavailable"
  );
}
const crewId = (u: Resource) => "R · " + u.unit_id;
const icons = [Flame, RadioTower, Network, ListOrdered, Truck];
const names = [
  "Currently Ignited Units",
  "Upcoming Ignition Units",
  "Fire Propagation Network",
  "Priority Ranking",
  "Resource Optimization",
];
type Props = {
  state: Snapshot;
  selected: string | null;
  choose: (id: string) => void;
  clearSelection: () => void;
  horizon: string;
  changeHorizon: (h: string) => void;
  overlay: boolean;
  toggle: (show: boolean) => void;
  link: string | null;
  pick: (e: Edge) => void;
  query: string;
};
export function CommandIntelligence({
  state,
  selected,
  choose,
  clearSelection,
  horizon,
  changeHorizon,
  overlay,
  toggle,
  link,
  pick,
  query,
}: Props) {

  const panel = useRef<HTMLDivElement>(null);
  function showSection(index: number) {
    const root = panel.current;
    const body = root?.querySelector<HTMLElement>(".intel-scroll");
    const section = root?.querySelector<HTMLDetailsElement>(`[data-section="${index}"]`);
    if (!root || !body || !section) return;
    section.open = true;
    const scroll = getComputedStyle(body).overflowY === "visible" ? root : body;
    const offset = section.getBoundingClientRect().top - scroll.getBoundingClientRect().top;
    scroll.scrollTop += offset;
    section.querySelector("summary")?.focus({preventScroll:true});
  }
  const [expanded, setExpanded] = useState<number[]>([]);
  const units = state.regions,
    crews = state.resources;
  const ranked = state.session ? units : [];
  const forecast = state.spread?.horizons[horizon];
  const edges = forecast?.edges ?? [];
  const active = units.filter(u => state.spread
    ? state.spread.active.includes(u.unit_id) : u.estimated_burning_cells > 0);
  const upcoming = units.filter(u => forecast?.upcoming.includes(u.unit_id));
  const statuses = Object.fromEntries(units.map(u => [
    u.unit_id, unitFireStatus(state.fire, u, upcoming.includes(u)),
  ]));
  const focus = units.find(u => u.unit_id === selected);
  const connection = edges.find(e => edgeId(e) === link);
  const critical = units.filter((u) => u.threat_category === "Critical");
  const counts = [
    active.length,
    upcoming.length,
    edges.length,
    ranked.length,
    crews.length,
  ];
  const match = (s: string) =>
    s.toLowerCase().includes(query.trim().toLowerCase());
  const zone = (id: string) => (
    <button
      className={"zone " + (selected === id ? "chosen" : "")}
      onClick={() => choose(id)}
    >
      {id}
    </button>
  );
  const assigned = (id: string) =>
    crews
      .filter((r) => r.assigned_geo_unit === id)
      .map(crewId)
      .join(", ");
  const risk = (s: Spread) => (
    <span className={s.hits === state.spread?.runs ? "high" : s.hits > 1 ? "moderate" : "low"}>
      {s.hits}/{state.spread?.runs} runs · {s.expected} new cells · {s.expected} ha · {horizon} min
    </span>
  );

  const unavailable = !state.fire
    ? "No fire observations or initial state supplied."
    : !state.info.modes.length
      ? "Forecast unavailable for these inputs. Review the attribute recommendations."
      : "Initialize to calculate regional forecasts.";
  return (
    <div className="intel" ref={panel}>
      <div className="intel-overview">
      <div className="intel-title">
        <h2>Regional Intelligence</h2>
        <span className={critical.length ? "critical" : "quiet"}>
          {state.session ? critical.length + " critical" : "Preview"}
        </span>
      </div>
      <div className="brief" role="group" aria-label="Jump to intelligence section">
        {["Burning", "Upcoming", "Links", "Top priority", "Free crews"].map((label, index) => (
          <button key={label} type="button" title={"Go to " + names[index]}
            className={index === 0 ? "critical" : index === 1 ? "high" : ""}
            onClick={() => showSection(index)}>
            <b>{[state.fire ? active.length : "—", forecast ? upcoming.length : "—",
              forecast ? edges.length : "—", ranked[0]?.unit_id ?? "—", state.available_resources ?? "—"][index]}</b>
            {label}
          </button>
        ))}
      </div>
      <div className="unit-guide"><strong>All 16 units</strong><span>{state.origin ?? "Fire state unavailable"}</span></div>
      <div className="unit-map" aria-label="Forest regions">
        {Array.from({length:16}, (_,i) => {
          const id = "U" + (i + 1);
          const status = statuses[id] ?? unitFireStatus(null, undefined, false);
          const incoming = forecast?.upcoming.includes(id) && status.state !== "incoming";
          return <button key={id} type="button" aria-label={id + " · " + status.detail}
            title={status.detail} aria-pressed={id === selected} data-state={status.state}
            data-incoming={incoming}
            data-target={connection?.target === id} onClick={() => choose(id)}>
            <strong>{id}</strong>
            <span>{status.label}
              {status.state === "fire" && !!status.percent && <small>{status.percent}% burned</small>}
              {incoming && <small>Incoming</small>}
            </span>
            {!!status.percent && <i className="burn-extent" aria-hidden="true" style={{width: status.percent + "%"}} />}
          </button>;
        })}
      </div>
      {selected ? <div className="focus-card" aria-live="polite">
        <button className="close-focus" aria-label="Return to all units" onClick={clearSelection}><X size={16} /></button>
        <strong>{selected} · {focus?.estimated_burning_cells ? focus.severity + " · " : ""}{statuses[selected]?.detail ?? "Fire state unavailable"}</strong>
        {state.session && focus && <p>Priority #{focus.priority_rank} · {focus.intervention} · {assigned(selected) || "No crew assigned"}</p>}
        {connection ? <p>Source {connection.source} → target {connection.target} · {risk(connection)} · {factors(connection)}</p>
          : forecast && <p>From {forecast.incoming[selected]?.join(", ") || "none"} · Threatens {forecast.outgoing[selected]?.join(", ") || "no other unit"}</p>}
      </div> : <p className="map-help">Select a unit to locate it in the forest and see its response plan.</p>}
      </div>
      <div className="intel-scroll" role="region" aria-label="Forecast and response details" tabIndex={0}>
      {state.info.missing.length > 0 && (
        <p className="caution">
          Providing{" "}
          {state.info.missing
            .map((f) =>
              f === "wind_toward_target_ms"
                ? "directional wind"
                : f === "moisture"
                  ? "fuel moisture"
                  : f.replaceAll("_", " "),
            )
            .join(", ")} could improve propagation prediction performance.
        </p>
      )}
      {(
        <>
          <div className="intel-options">
            <strong>Forecast</strong>
            {["10", "30", "60"].map((h) => (
              <button
                key={h}
                disabled={!state.spread}
                aria-pressed={h === horizon}
                onClick={() => changeHorizon(h)}
              >
                {h} min
              </button>
            ))}
            <label>
              <input
                type="checkbox"
                checked={overlay}
                disabled={!state.spread}
                onChange={(e) => toggle(e.target.checked)}
              />{" "}
              Map arrows
            </label>
          </div>
          <p className="map-help">{state.session ? "Run counts are not probabilities. " + (state.ignition_grid ? "Separate ignition susceptibility is available in Forest layer." : "Independent ignition needs compatible terrain, access and weather features.") : unavailable}</p>
        </>
      )}
      {names.map((name, tab) => {
        const Icon = icons[tab];
        const canExpand = tab < 3 && counts[tab] > 2 && !query.trim();
        const limited = canExpand && !expanded.includes(tab);
        return (
        <details className="intel-section" key={name} open={tab < 3} data-section={tab}>
          <summary><Icon size={16} />{name} <b>{!forecast && (tab===1 || tab===2) || !state.session && tab===3 || !state.fire && tab===0 ? "—" : counts[tab]}</b></summary>
          <div className="intel-list" data-limited={limited} key={horizon}>
        {tab === 0 && (
          <>
            {!state.fire ? (
              <p>{unavailable}</p>
            ) : !active.length ? (
              <p className="low">
                No active fire detected in the current simulation state
              </p>
            ) : null}
            {active
              .filter((u) => match(u.unit_id))
              .map((u) => (
                <article
                  key={u.unit_id}
                  className={selected === u.unit_id ? "chosen" : ""}
                >
                  <div>
                    {zone(u.unit_id)}{" "}
                    <strong>
                      {u.estimated_burning_cells}{" "}
                      {u.estimated_burning_cells === 1 ? "cell" : "cells"} ·{" "}
                      {u.estimated_burning_cells} ha
                    </strong>
                    <span className="critical">{u.severity}</span>
                  </div>
                  <details open={selected === u.unit_id}>
                  <summary>Trend, crews and spread</summary>
                  <p>
                    {u.active_delta == null
                      ? "Trend pending"
                      : u.active_delta === 0
                        ? "Stable"
                        : (u.active_delta > 0 ? "+" : "") +
                          u.active_delta +
                          " active cells / 10 min"}{" "}
                    ·{" "}
                    {u.observation_coverage == null
                      ? "Coverage unavailable"
                      : (u.observation_coverage * 100).toFixed(1) +
                        "% observed at checkpoint"}
                  </p>
                  <p>
                    {u.new_ignitions != null && (
                      <>
                        {u.new_ignitions} new · {u.suppressed} suppressed to
                        date ·{" "}
                      </>
                    )}
                    {assigned(u.unit_id)
                      ? "Responding · " + assigned(u.unit_id)
                      : "Active · no assigned crews"}
                  </p>
                  {forecast && <p>
                    Threatens {forecast.outgoing[u.unit_id]?.map(id => (
                      <button key={id} className="source" onClick={() => pick(edges.find(e => e.source === u.unit_id && e.target === id)!)}>{id}</button>
                    )) ?? "no other unit"} · Incoming from {(forecast.incoming[u.unit_id] ?? []).join(", ") || "none"} · {horizon} min
                  </p>}
                  </details>
                </article>
              ))}
          </>
        )}
        {(tab===1 || tab===2) && !forecast && <p>{unavailable}</p>}
        {tab === 1 && forecast && (
          <>
            {!upcoming.length && (
              <p className="quiet">{active.length === 16 ? "All 16 units are already burning. Incoming spread is shown in the network." : "No additional units reached within " + horizon + " minutes."}</p>
            )}
            {upcoming
              .filter((u) => match(u.unit_id))
              .map((u) => {
                const s = forecast.units[u.unit_id];
                const sources = forecast.incoming[u.unit_id].map(id => edges.find(e => e.source === id && e.target === u.unit_id)!);
                return (
                  <article key={u.unit_id}>
                    <div>
                      {zone(u.unit_id)}
                      {risk(s)}
                    </div>
                    <p>
                      From{" "}
                      {sources.map((e) => (
                        <button
                          className="source"
                          key={e.source}
                          onClick={() => pick(e)}
                        >
                          {e.source}
                        </button>
                      ))}{" "}
                      · First simulated arrival +{s.first_min} min
                    </p>
                    <p>{factors(s)}</p>
                    <p>Advisory only · {u.intervention} and monitor the incoming front</p>
                  </article>
                );
              })}

          </>
        )}
        {tab === 2 && forecast && (
          <>
            {!edges.length && (
              <p>No cross-region transition in this forecast window.</p>
            )}
            {edges
              .filter((e) => match(e.source + " " + e.target))
              .map((e) => (
                <article
                  key={edgeId(e)}
                  className={link === edgeId(e) ? "chosen" : ""}
                >
                  <div>
                    <button className="zone" onClick={() => pick(e)}>
                      {e.source} → {e.target}
                    </button>
                    {risk(e)}
                  </div>
                  <details open={link === edgeId(e)}>
                  <summary>Route and conditions · first arrival +{e.first_min} min</summary>
                  <p>
                    {e.paths.map(path => (path.length === 2 ? "Direct" : "Indirect via " + path.slice(1,-1).join(" → "))).join(" · ")} · First entry +{e.first_min} min · ({e.witness[0].join(", ")})
                    → ({e.witness[1].join(", ")})
                  </p>
                  <p>{factors(e)}</p>
                  </details>
                </article>
              ))}
            <p>
              Origin follows the strongest contributing neighbor at each
              simulated ignition. Entry coordinates show a sample step on that
              path.
            </p>
          </>
        )}
        {tab === 3 && (
          <>
            {!state.session && <p>{unavailable}</p>}
            {ranked
              .filter((u) => match(u.unit_id))
              .map((u) => (
                <article key={u.unit_id}>
                  <div>
                    #{u.priority_rank} {zone(u.unit_id)}
                    <strong>{u.threat_score} heuristic pts</strong>
                    <span className={u.threat_category.toLowerCase()}>
                      {u.threat_category}
                    </span>
                  </div>
                  <p>
                    {statuses[u.unit_id].detail} · {u.reason === "vulnerability"
                      ? "Vulnerability"
                      : u.reason + " · vulnerability"}{" "}
                    {u.vulnerability_score?.toFixed(2) ?? "unavailable"}
                  </p>
                  <p>
                    {u.intervention} · {assigned(u.unit_id) || "Unassigned"}
                  </p>
                  <details>
                    <summary>Score breakdown</summary>
                    {Object.entries(u.score_parts).map(([k, v]) => (
                      <p key={k}>
                        {k} · {v} pts
                      </p>
                    ))}
                    <p>
                      Nearest access{" "}
                      {u.access_min == null
                        ? "unavailable"
                        : u.access_min + " min"}{" "}
                      · Infrastructure{" "}
                      {u.exposed_cells == null
                        ? "unavailable"
                        : u.exposed_cells + " cells near infrastructure"}
                    </p>
                  </details>
                </article>
              ))}
          </>
        )}
        {tab === 4 && (
          <>
            {!crews.length && <p>No firefighting resources supplied.</p>}
            {state.strategy === "none" &&
              crews.some((r) => r.remaining_capacity_cells != null) && (
                <p className="caution">No dispatch · recommendations only</p>
              )}
            {crews
              .filter((r) =>
                match(
                  r.unit_id +
                    " " +
                    r.status +
                    " " +
                    (r.assigned_geo_unit ?? ""),
                ),
              )
              .map((r) => {
                const rec = state.recommendations?.[r.unit_id];
                return (
                  <article key={r.unit_id}>
                    <div>
                      <strong>{crewId(r)}</strong>
                      {r.assigned_geo_unit && zone(r.assigned_geo_unit)}
                      <span>{r.status}</span>
                    </div>
                    <p>
                      Position ({r.row}, {r.col}) ·{" "}
                      {r.litres != null
                        ? r.litres + " L"
                        : r.remaining_capacity_cells + " cells remaining"}{" "}
                      ·{" "}
                      {r.remaining_cooldown == null
                        ? "Cooldown unavailable"
                        : r.remaining_cooldown * 10 + " min cooldown"}
                    </p>
                    {r.target ? (
                      <p>
                        Suppress at ({r.target.join(", ")}) · ETA {r.eta_min}{" "}
                        min
                      </p>
                    ) : (
                      <p>No active assignment</p>
                    )}
                    {rec && (
                      <p>
                        Recommended {zone(rec.zone)} · {rec.intervention} at (
                        {rec.target.join(", ")}) · ETA {rec.eta_min} min
                      </p>
                    )}
                    {!rec && state.session && r.litres == null && (
                      <p>{r.remaining_cooldown > 0 ? "Wait for cooldown" : r.remaining_capacity_cells < 1 ? "Replenish capacity" : "Stand by · no eligible target assigned"}</p>
                    )}
                    {r.litres != null && (
                      <p>
                        Base position only. Litres cannot establish suppression
                        capacity in cells.
                      </p>
                    )}
                  </article>
                );
              })}
          </>
        )}
          </div>
          {canExpand && <button className="intel-more" aria-expanded={!limited}
            onClick={() => setExpanded(current => limited ? [...current,tab] : current.filter(i => i !== tab))}>
            {limited ? "Show all " + counts[tab] + (tab === 2 ? " links" : " units") : "Show fewer"}
          </button>}
        </details>
      );})}
      </div>
    </div>
  );
}
