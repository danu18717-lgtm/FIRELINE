"""Causal weather replay and independent ignition susceptibility for the command view."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import BASE_DIR
from .weather_reconstruction_service import reconstruct_weather_fields, wind_from_deg_to_uv


def weather_source(weather, timeline, scenario, start, grid):
    if not weather.empty:
        packets = weather.loc[weather.scenario_id == scenario].copy()
        for key in ("temp_c", "humidity_pct"):
            if key not in packets:
                packets[key] = np.nan
        coords = grid("x_m"), grid("y_m")
        return dict(kind="Stations", start=start, packets=packets,
                    coordinates=coords if np.isfinite(coords).all() else None)
    if not timeline.empty:
        rows = timeline.loc[timeline.scenario_id == scenario].sort_values("step")
        return dict(kind="Scenario", start=start, rows=rows)
    return dict(kind="Static", start=0)


def refresh_weather(s):
    source = s["weather_source"]
    step = source["start"] + s["step"]
    kind = source["kind"]
    temp = humidity = dead = age = None
    if kind == "Stations":
        w = reconstruct_weather_fields(source["packets"], s["scenario"], step,
                                       coordinates=source["coordinates"])
        if w["station_count"]:
            s["wind"] = [np.asarray(w[k]) for k in ("wind_u_grid", "wind_v_grid")]
            temp, humidity = w["temp_c_grid"], w["humidity_pct_grid"]
            age = round(w["mean_obs_age"] * 10, 1)
    elif kind == "Scenario":
        rows = source["rows"]
        rows = rows[rows.step <= step]
        if not rows.empty:
            row = rows.iloc[-1]
            u, v = wind_from_deg_to_uv(row.wind_speed_ms, row.wind_direction_from_deg)
            if np.isfinite([u,v]).all():
                s["wind"] = [np.full((64,64), x) for x in (u,v)]
            temp, humidity = row.get("temperature_c"), row.get("relative_humidity_pct")
            dead = row.get("dead_fuel_moisture_pct")
            age = int(step - row.step) * 10
            if dead is not None and np.isfinite(dead) and 0 <= dead <= 100:
                # Same 60:40 dead/base blend as the training scenario generator.
                s["layers"]["moisture"] = .6 * dead / 100 + .4 * s["base_moisture"]

    def mean(x):
        return round(float(np.mean(x)), 2) if x is not None and np.isfinite(x).all() else None

    u, v = s["wind"]
    speed = mean(np.hypot(u, v))
    direction = None
    if speed and np.hypot(u.mean(), v.mean()) > 1e-6:
        direction = round(float(np.degrees(np.arctan2(-u.mean(), -v.mean())) % 360), 1) % 360
    s["conditions"] = dict(source=kind, age_min=age, speed=speed, direction=direction,
                           temperature=mean(temp), humidity=mean(humidity), dead=mean(dead),
                           moisture=mean(s["layers"]["moisture"] * 100))


def ignition_inputs(grid, source):
    if source["kind"] != "Scenario":
        return None
    fields = {k: grid(k) for k in ("slope_deg", "aspect_deg", "base_moisture_pct",
              "dist_to_road_m", "dist_to_settlement_m", "vegetation_density")}
    if not all(np.isfinite(v).all() for v in fields.values()):
        return None
    return fields


def susceptibility(s):
    fields, weather = s["ignition_inputs"], s["conditions"]
    if fields is None or weather["source"] != "Scenario" or any(weather[k] is None for k in ("temperature","humidity","dead","speed")):
        return None
    data = {k: v.ravel() for k, v in fields.items()}
    data.update(elevation_m=s["layers"]["elevation"].ravel(),
                temperature_c=weather["temperature"], relative_humidity_pct=weather["humidity"],
                wind_speed_ms=weather["speed"], wind_direction_from_deg=weather["direction"] or 0,
                dead_fuel_moisture_pct=weather["dead"], lightning_flag=0,
                human_access_index=.6/(1+data["dist_to_road_m"]/300)
                                  + .4/(1+data["dist_to_settlement_m"]/400))
    from app.api.dependencies import ml_adapter
    scores = ml_adapter.ignition_from_features(pd.DataFrame(data)).reshape(64,64)
    scores[(s["fire"] != 0) | (s["layers"]["vegetation_density"] <= 0)] = 0
    return np.round(scores, 6).tolist()


@lru_cache(maxsize=1)
def validation():
    def metrics(folder):
        return json.loads((BASE_DIR / folder / "metrics.json").read_text())["test_metrics"]
    full, adaptive = metrics("operational_ml"), metrics("adaptive_ml")
    ignition = json.loads((BASE_DIR.parent / "deploy_fireline/model_metrics.json").read_text())["ignition_validation"]
    return dict(operational_ml=[full["roc_auc"], full["average_precision"], full["f1"], full["brier_score"]],
                adaptive_ml=[adaptive["test_roc_auc"], adaptive["test_ap"], adaptive["test_f1_at_03"], adaptive["test_brier"]],
                ignition=[ignition["roc_auc"], None, ignition["f1"], ignition["brier_score"]])
