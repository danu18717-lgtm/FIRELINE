"""Command snapshots use registered tables and isolated, versioned simulation state."""

from copy import deepcopy
from dataclasses import asdict
from threading import RLock
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import HTTPException
from adaptive_ml.predict_adaptive import FEATURES
from .organizer_simulation_service import get_predictor, run_organizer_forecast
from .organizer_containment_service import (
    OrganizerResource,
    step_organizer_containment,
    reachable_targets,
    plan_dispatch,
)
from .organizer_regional_intelligence import (
    build_organizer_regional_intelligence,
    rank_command_regions,
)
from .command_environment import weather_source, refresh_weather, ignition_inputs, susceptibility, validation
from .sensor_fusion_service import reconstruct_fire_state
from .weather_reconstruction_service import (
    reconstruct_weather_fields,
    wind_from_deg_to_uv,
)

sessions = {}
lock = RLock()
strategies = {"none", "nearest_greedy", "priority_greedy", "improved_optimized", "frontline"}


def find(record, fields):
    return next(
        (t for t in record.raw_tables.values() if set(fields.split()) <= set(t)),
        pd.DataFrame(),
    )


def sources(record):
    thermal = find(
        record,
        "scenario_id packet_id source_id cell_id event_step available_step thermal_value thermal_unit",
    )
    checkpoints = find(record, "scenario_id cutoff_step cutoff_minute")
    events = find(record, "weather_scenario event_id ignition_cells start_step")
    if not thermal.empty:
        return {
            str(sc): sorted(
                map(int, checkpoints.loc[checkpoints.scenario_id == sc, "cutoff_step"])
            )
            if not checkpoints.empty
            else sorted(map(int, group.available_step.dropna().unique()))
            for sc, group in thermal.groupby("scenario_id")
        }
    if not events.empty:
        return {
            str(sc): list(group.event_id)
            for sc, group in events.groupby("weather_scenario")
        }
    return {"Terrain": ["Snapshot"]}


def terrain(record):
    for table in record.raw_tables.values():
        if not ({"elevation", "elevation_m"} & set(table)):
            continue
        if "ignition" in table or "event_step" in table:
            continue
        df = table.copy()
        if {"row", "col"} <= set(df):
            r, c = df.row, df.col
        elif "cell_id" in df:
            idx = df.cell_id.astype(str).str.lstrip("C").astype(int)
            r, c = idx // 64, idx % 64
        elif {"x_m", "y_m"} <= set(df):
            r, c = df.y_m.rank(method="dense") - 1, df.x_m.rank(method="dense") - 1
        else:
            continue
        df = (
            df.assign(_r=r, _c=c)
            .drop_duplicates(["_r", "_c"])
            .sort_values(["_r", "_c"])
        )
        rows, cols = int(r.max() + 1), int(c.max() + 1)
        if (
            rows * cols != len(df)
            or r.min() != 0
            or c.min() != 0
            or rows * cols > 1000000
        ):
            continue

        def grid(*names):
            for name in names:
                if name in df:
                    return (
                        pd.to_numeric(df[name], errors="coerce")
                        .to_numpy(dtype=float)
                        .reshape(rows, cols)
                        .copy()
                    )
            return np.full((rows, cols), np.nan)

        elev = grid("elevation", "elevation_m")
        if "elevation_unit" in df:
            elev[
                df.elevation_unit.str.lower()
                .isin(["ft", "feet"])
                .to_numpy()
                .reshape(elev.shape)
            ] *= 0.3048
        if not np.isfinite(elev).all():
            raise ValueError("Provide finite elevation for every cell.")
        cover = (
            df.get("land_cover", df.get("fuel_type", pd.Series("", index=df.index)))
            .astype(str)
            .str.lower()
        )

        def mask(kind):
            return cover.str.contains(kind).to_numpy().reshape(elev.shape) | (
                grid("is_" + kind, kind) == 1
            )

        water, road, town = mask("water"), mask("road"), mask("settlement")
        blocked = water | road | town | (grid("burnable") == 0)
        fuel = grid("fuel_density")
        fuel[(fuel < 0) | (fuel > 1)] = np.nan
        veg = grid("vegetation_density", "fuel_density")
        veg[blocked | (veg < 0) | (veg > 1)] = 0
        moist = grid("fuel_moisture", "moisture", "base_moisture_pct")
        if "base_moisture_pct" in df and not {"moisture", "fuel_moisture"} & set(df):
            moist /= 100
        moist[(moist < 0) | (moist > 1)] = np.nan
        notes = []
        if "vegetation_density" not in df and "fuel_density" in df:
            notes.append("Tree density approximated from fuel.")
        if np.isfinite(moist).any() and np.isnan(moist).any():
            notes.append(
                f"{np.isnan(moist).sum()} moisture gaps estimated by cover or dataset median."
            )
            values = pd.Series(moist.ravel(), index=df.index)
            moist = (
                values.fillna(values.groupby(cover).transform("median"))
                .fillna(values.median())
                .to_numpy()
                .reshape(elev.shape)
            )
        if np.isfinite(fuel).any():
            if np.isnan(fuel).any():
                notes.append("Invalid fuel cells excluded from spread.")
            fuel[np.isnan(fuel) | blocked] = 0
        else:
            fuel[blocked] = 0
        known = {"critical_infrastructure"} | set(
            "cell_id x_m y_m elevation elevation_m elevation_unit row col slope_deg vegetation_density fuel_density fuel_moisture moisture base_moisture_pct land_cover fuel_type is_water is_road is_settlement water road settlement burnable fire burning burning_now initial_fire fire_state wind_u wind_v wind_u_ms wind_v_ms wind_speed_ms wind_speed wind_from_deg wind_direction_from_deg".split()
        )
        from scipy.ndimage import binary_dilation

        critical = grid("critical_infrastructure") > 0
        exposure = binary_dilation(town | critical, structure=np.ones((3, 3), bool))
        layers = dict(
            elevation=elev,
            vegetation_density=np.nan_to_num(veg),
            water_barriers=water.astype(int),
            road_barriers=road.astype(int),
            settlement_locations=town.astype(int),
            infrastructure=exposure
            if {"critical_infrastructure", "settlement", "is_settlement"} & set(df)
            or town.any()
            else np.full(elev.shape, np.nan),
            moisture=moist,
            fuel_density=fuel,
            land_cover=cover.to_numpy().reshape(elev.shape),
            slope_deg=grid("slope_deg"),
        )
        return layers, grid, notes, sorted(set(table) - known)
    raise ValueError(
        "Provide a complete rectangular elevation grid with row/col, cell_id or x_m/y_m."
    )


def eligibility(present):
    metrics = get_predictor("adaptive_ml").combo_metrics

    def ap(features):
        return metrics.get(",".join(f for f in FEATURES if f in features), {}).get(
            "val_ap"
        )

    score = ap(present)
    missing = [f for f in FEATURES if f not in present]
    gains = {
        f: round(ap(present + [f]) - score, 4)
        if score is not None and ap(present + [f]) is not None
        else None
        for f in missing
    }
    missing.sort(key=lambda f: gains[f] if gains[f] is not None else -2, reverse=True)
    modes = (
        ["operational_ml", "adaptive_ml", "physics_only"]
        if not missing
        else (["adaptive_ml"] if (score or 0) >= 0.25 else [])
    )
    return dict(present=present, missing=missing, gains=gains, modes=modes, ap=score)


def prepare(record, scenario, checkpoint, ignition=None):
    layers, grid, notes, ignored = terrain(record)
    elev, fuel, moist = (layers[k] for k in ("elevation", "fuel_density", "moisture"))
    shape = elev.shape
    fit = shape == (64, 64)
    for axis, coord in enumerate(("y_m", "x_m")):
        xy = grid(coord)
        if np.isfinite(xy).any() and not np.allclose(abs(np.diff(xy, axis=axis)), 100):
            fit = False
    if not fit:
        notes.append(
            "Simulation needs a 64 × 64 grid at 100 m spacing. Preview scaled to fit."
        )
    elif not np.isfinite(grid("x_m")).any():
        notes.append("Using FIRELINE’s 100 m cell convention.")
    wind = [grid("wind_u", "wind_u_ms"), grid("wind_v", "wind_v_ms")]
    fire = grid("initial_fire", "fire_state", "burning", "fire", "burning_now")
    recon = None
    resources = []
    static_units = []
    thermal = find(
        record,
        "scenario_id packet_id source_id cell_id event_step available_step thermal_value thermal_unit",
    )
    weather = find(
        record,
        "scenario_id packet_id station_id available_step event_step x_m y_m wind_speed wind_from_deg",
    )
    events = find(record, "weather_scenario event_id ignition_cells start_step")
    feed = dict(kind="Static", start=0)
    if fit and not thermal.empty:
        if "quality_hint" not in thermal:
            thermal = thermal.assign(quality_hint=np.nan)
        recon = reconstruct_fire_state(
            thermal,
            scenario,
            int(checkpoint),
            method="latest",
            threshold=0.5,
            window_steps=6,
        )
        if recon["observation_coverage"] > 0:
            fire = np.array(recon["burning_grid"])
        if not weather.empty:
            feed = weather_source(weather, pd.DataFrame(), scenario, int(checkpoint), grid)
            xy = (grid("x_m"), grid("y_m"))
            w = reconstruct_weather_fields(
                weather.reindex(
                    columns=weather.columns.union(["temp_c", "humidity_pct"])
                ),
                scenario,
                int(checkpoint),
                coordinates=xy if np.isfinite(xy).all() else None,
            )
            if w.get("station_count"):
                wind = [np.asarray(w[k]) for k in ("wind_u_grid", "wind_v_grid")]
    elif fit and not events.empty:
        event = events[
            (events.event_id == checkpoint) & (events.weather_scenario == scenario)
        ].iloc[0]
        fire = np.zeros(shape)
        for cid in str(event.ignition_cells).split(";"):
            fire.flat[int(cid)] = 1
        timeline = find(
            record,
            "scenario_id step wind_speed_ms wind_direction_from_deg scenario_name",
        )
        if not timeline.empty:
            feed = weather_source(pd.DataFrame(), timeline, scenario, int(event.start_step), grid)
            row = timeline[
                (timeline.scenario_id == scenario) & (timeline.step == event.start_step)
            ]
            if not row.empty:
                wind = [
                    np.full(shape, x)
                    for x in wind_from_deg_to_uv(
                        row.iloc[0].wind_speed_ms, row.iloc[0].wind_direction_from_deg
                    )
                ]
        for unit in find(
            record, "unit_id start_row start_col water_capacity_litres unit_type"
        ).itertuples():
            static_units.append(
                dict(
                    unit_id=str(unit.unit_id),
                    row=int(unit.start_row),
                    col=int(unit.start_col),
                    unit_type=unit.unit_type,
                    status="At base",
                    litres=unit.water_capacity_litres,
                )
            )
        notes.append(
            "Synthetic event ignition. Water in litres cannot establish suppression capacity in cells."
        )
    if not all(np.isfinite(x).all() for x in wind):
        speed = grid("wind_speed_ms", "wind_speed")
        direction = grid("wind_from_deg", "wind_direction_from_deg")
        if np.isfinite(speed).all() and np.isfinite(direction).all():
            wind = [
                -speed * np.sin(np.radians(direction)),
                -speed * np.cos(np.radians(direction)),
            ]
    if not all(np.isfinite(x).all() for x in wind):
        wind = [np.full(shape, np.nan) for _ in range(2)]
    for u in find(
        record, "unit_id start_cell speed_m_per_min capacity_cells cooldown_min"
    ).itertuples():
        r, c = divmod(int(str(u.start_cell).lstrip("C")), 64)
        if 0 <= r < shape[0] and c < shape[1]:
            resources.append(
                OrganizerResource(
                    str(u.unit_id),
                    r,
                    c,
                    u.speed_m_per_min / 10,
                    u.capacity_cells,
                    u.capacity_cells,
                    round(u.cooldown_min / 10),
                )
            )
    present = [
        f
        for f, ok in zip(
            FEATURES,
            [
                np.isfinite(fuel).all(),
                np.isfinite(moist).all(),
                fit,
                np.isfinite(wind[0]).all(),
                fit,
            ],
        )
        if ok
    ]
    info = eligibility(present)
    if (
        not static_units
        and "fuel_density" not in present
        and not (
            np.isfinite(grid("burnable")).all() or (layers["land_cover"] != "").all()
        )
    ):
        info["modes"] = []
        notes.append("Supply fuel density or a burnability map to constrain spread.")
    if (
        static_units
        and np.isfinite(grid("vegetation_density")).all()
        and len(present) == 4
        and "fuel_density" not in present
    ):
        info["modes"].append("physics_only")
        notes.append(
            "Physics uses vegetation density as a fuel proxy. Synthetic units shown at base only."
        )
        fuel[layers["vegetation_density"] <= 0] = 0
    can_seed = bool(fit and np.isnan(fire).all() and info["modes"] and thermal.empty and events.empty)
    if ignition is not None:
        if (not can_seed or not isinstance(ignition, list) or len(ignition) != 2
                or any(type(x) is not int or not 0 <= x < 64 for x in ignition)):
            raise ValueError("Choose a cell on compatible terrain without a fire observation.")
        if layers["vegetation_density"][tuple(ignition)] <= 0:
            raise ValueError("Choose a vegetated cell outside water, roads and settlements.")
        fire = np.zeros(shape, dtype=int)
        fire[tuple(ignition)] = 1
    info["can_seed"] = can_seed
    if not fit or not np.isin(fire, [0, 1, 2]).all():
        info["modes"] = []
        fire = None
        notes.append(
            "Place a manual ignition in the forest or supply an initial fire grid." if can_seed
            else "Simulation needs a compatible initial fire grid or thermal observations."
        )
    else:
        fire = fire.astype(int)
    if info["modes"] and not (
        np.isfinite(moist).all() and np.isfinite(layers["fuel_density"]).all()
    ):
        notes.append(
            "Fuel or moisture unavailable. Vulnerability omitted from ranking."
        )
    info.update(
        notes=notes,
        ignored=ignored,
        shape=shape,
        derived=[f for f in present if f in FEATURES[2:]],
    )
    state = dict(
        manual=ignition,
        weather_source=feed,
        base_moisture=moist.copy(),
        ignition_inputs=ignition_inputs(grid, feed),
        info=info,
        layers=layers,
        scenario=scenario,
        checkpoint=checkpoint,
        fire=fire,
        wind=wind,
        resources=resources,
        static_units=static_units,
        recon=recon,
        step=0,
        suppressed=set(),
        rng=np.random.default_rng(42),
    )
    refresh_weather(state)
    return state


def snapshot(s, include_layers=False):
    fg = s["fire"]
    out = dict(
        step=s["step"],
        conditions=s["conditions"],
        fire=None if fg is None else fg.tolist(),
        resources=[asdict(u) for u in s["resources"]] + s["static_units"],
        regions=[],
        info=s["info"],
        mode=s.get("mode"),
    )
    if include_layers:
        out["validation"] = validation()
        out["layers"] = {
            k: v.tolist()
            for k, v in s["layers"].items()
            if v.dtype == object or np.isfinite(v).all()
        }
    if s.get("mode") and not s.get("benchmark"):
        try:
            out["ignition_grid"] = susceptibility(s)
        except (ImportError, OSError, ValueError, AttributeError):
            out["ignition_grid"] = None
            out["ignition_error"] = "Ignition model unavailable. Check the local model bundle."
    if not s.get("mode"):
        if fg is not None:
            from .regional_intelligence_service import get_unit_bounds

            out["origin"] = (
                "Estimated from thermal observations" if s["recon"] else "Dataset initial state"
            )
            for i in range(1, 17):
                zone = f"U{i}"
                a, b, c, d = get_unit_bounds(zone)
                count = int((fg[a:b, c:d] == 1).sum())
                out["regions"].append(
                    dict(
                        unit_id=zone,
                        estimated_burning_cells=count,
                        active_delta=None,
                        severity="Severe"
                        if count >= 26
                        else "Elevated"
                        if count >= 6
                        else "Limited"
                        if count
                        else "Inactive",
                        observation_coverage=s["recon"]["units_summary"][i - 1][
                            "observation_coverage"
                        ]
                        if s["recon"]
                        else None,
                    )
                )
        if s["manual"] is not None:
            out["origin"] = "Manual simulation start"
        return out
    elev, fuel, moist = (
        s["layers"][k] for k in ("elevation", "fuel_density", "moisture")
    )
    fc = run_organizer_forecast(
        fg,
        elev,
        fuel,
        moist,
        *s["wind"],
        mode=s["mode"],
        agg_method="noisy_or",
        n_runs=3,
        base_seed=42 + s["step"],
        horizon_steps=6,
        track_spread=True,
        infrastructure=s["layers"]["infrastructure"]
        if np.isfinite(s["layers"]["infrastructure"]).all()
        else None,
    )
    recon = deepcopy(s["recon"]) or dict(
        scenario_id=s["scenario"],
        cutoff_step=0,
        units_summary=[
            dict(unit_id=f"U{i}", observed_cells=0, observation_coverage=0)
            for i in range(1, 17)
        ],
    )
    for unit in recon["units_summary"]:
        r, c = divmod(int(unit["unit_id"][1:]) - 1, 4)
        unit["estimated_burning_cells"] = int(
            (fg[r * 16 : r * 16 + 16, c * 16 : c * 16 + 16] == 1).sum()
        )
    measured_fuel = "fuel_density" in s["info"]["present"]
    intel = build_organizer_regional_intelligence(
        recon, fc, fuel if measured_fuel else np.full_like(fuel, np.nan), moist * 100
    )
    out["regions"] = intel["ranked_units"]
    if not s["recon"]:
        for unit in out["regions"]:
            unit["observation_coverage"] = None
    out["spread"] = fc["spread"]
    out["origin"] = (
        "Simulated estimate"
        if s["step"]
        else "Estimated from thermal observations"
        if s["recon"]
        else "Dataset initial state"
    )
    if s["manual"] is not None and not s["step"]:
        out["origin"] = "Manual simulation start"
    routes = reachable_targets(s["resources"], fg, s["layers"]["water_barriers"])
    rank_command_regions(
        out["regions"], fc["spread"], fg, s.get("previous"), s["resources"], routes
    )
    from .regional_intelligence_service import get_unit_id

    for unit in out["regions"]:
        unit["suppressed"] = sum(
            get_unit_id(*cell) == unit["unit_id"] for cell in s["suppressed"]
        )
    s["scores"] = {u["unit_id"]: u["threat_score"] for u in out["regions"]}
    s["intelligence"] = out
    return allocate(s, routes)


def allocate(s, routes=None):
    if routes is None:
        routes = reachable_targets(
            s["resources"], s["fire"], s["layers"]["water_barriers"]
        )
    advice = plan_dispatch(
        s["resources"], s["fire"], routes, s["scores"], s["strategy"],
        reach=s["intelligence"]["spread"]["horizons"]["10"]["reach"]
    )
    out = dict(s["intelligence"], strategy=s["strategy"], recommendations=advice)
    out["resources"] = [
        dict(asdict(r), eta_min=advice[r.unit_id]["eta_min"] if r.target else None)
        for r in s["resources"]
    ] + s["static_units"]
    out["available_resources"] = sum(r.status == "Available" for r in s["resources"])
    return out


def initial_state(record, request):
    scenario, checkpoint = request["scenario"], request["checkpoint"]
    if checkpoint not in sources(record).get(scenario, []):
        raise ValueError("Select a listed scenario and checkpoint.")
    s = prepare(record, scenario, checkpoint, request.get("ignition"))
    if not request.get("mode"):
        return s
    if request["mode"] not in s["info"]["modes"]:
        raise ValueError("Engine unavailable for these attributes.")
    s["mode"] = request["mode"]
    if s["mode"] == "physics_only" and "fuel_density" not in s["info"]["present"]:
        s["layers"]["fuel_density"] = s["layers"]["vegetation_density"]
    s["strategy"] = (
        request.get("strategy", "nearest_greedy") if s["resources"] else "none"
    )
    if s["strategy"] not in strategies:
        raise ValueError("Unknown containment strategy.")
    return s


def run(record, request):
    s = initial_state(record, request)
    if not s.get("mode"):
        return snapshot(s, True)
    result = snapshot(s)
    key = uuid4().hex
    with lock:
        if len(sessions) >= 24:
            sessions.pop(next(iter(sessions)))
        sessions[key] = s
    return dict(result, session=key)


def advance(key, step, strategy, *, replan=False):
    with lock:
        current = sessions.get(key)
        if not current or current["step"] != step:
            raise HTTPException(409, "Session changed or expired. Initialize again.")
        if strategy not in strategies:
            raise HTTPException(422, "Unknown containment strategy.")
        s = deepcopy(current)
    if replan or strategy != s["strategy"]:
        s["strategy"] = strategy
        proposal = allocate(s)
        if replan:
            with lock:
                if sessions.get(key) is not current:
                    raise HTTPException(409, "Session changed. Initialize again.")
                new_key = uuid4().hex
                del sessions[key]
                sessions[new_key] = s
            return dict(proposal, session=new_key)
    tick(s)
    result = snapshot(s)
    with lock:
        if sessions.get(key) is not current:
            raise HTTPException(409, "Step already applied. Initialize again.")
        sessions[key] = s
    return dict(result, session=key)


def tick(s):
    s["previous"] = s["fire"].copy()
    s["fire"] = step_organizer_containment(
        s["resources"],
        s["fire"],
        s["layers"]["elevation"],
        s["layers"]["fuel_density"],
        s["layers"]["moisture"],
        *s["wind"],
        s["rng"],
        s["scores"],
        strategy=s["strategy"],
        planned=True,
        suppressed=s["suppressed"],
        mode=s["mode"],
    )
    s["step"] += 1
    refresh_weather(s)
