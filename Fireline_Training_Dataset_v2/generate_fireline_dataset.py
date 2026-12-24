#!/usr/bin/env python3
"""
Synthetic Fireline dataset generator (Ooty Hacks 2026, Mission 01).
Generalises the layers common to public wildfire datasets (Next Day Wildfire Spread,
WildfireSpreadTS, Cell2Fire inputs) onto a 64 x 64 grid, 100 m cells, 10-minute steps.
All data are SYNTHETIC. Fully reproducible: python generate_fireline_dataset.py --seed 2026 --out .
"""
import argparse, os, math
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default=".")
ap.add_argument("--events", type=int, default=60)
ap.add_argument("--ign_rows", type=int, default=20000)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
N, CELL, DT_MIN, STEPS_DAY = 64, 100.0, 10, 144
OUT = args.out
os.makedirs(f"{OUT}/data", exist_ok=True)
os.makedirs(f"{OUT}/raw_messy", exist_ok=True)

# ---------------------------------------------------------------- terrain / static layers
def smooth_noise(n, scale):
    f = rng.normal(size=(n, n))
    k = np.sqrt(np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2)
    out = np.real(np.fft.ifft2(np.fft.fft2(f) * np.exp(-(k * scale) ** 2)))
    return (out - out.min()) / (out.max() - out.min())

elev = 1800 + 420 * (0.6 * smooth_noise(N, 20) + 0.3 * smooth_noise(N, 9) + 0.1 * smooth_noise(N, 4))
gr, gc = np.gradient(elev, CELL)                      # rows = southward, cols = eastward
slope = np.degrees(np.arctan(np.hypot(gr, gc)))
aspect = np.degrees(np.arctan2(-gc, gr)) % 360        # compass bearing the slope faces (downhill)
e_n = (elev - elev.min()) / (elev.max() - elev.min())

veg_noise = smooth_noise(N, 14)
plant_noise = smooth_noise(N, 12)
wet = 0.6 * (1 - e_n) + 0.25 * (np.cos(np.radians(aspect)) > 0) + 0.15 * smooth_noise(N, 10)

rows_i, cols_i = np.indices((N, N))
water = (e_n < 0.05) & (smooth_noise(N, 6) > 0.35)
road = np.zeros((N, N), bool)
r_line = (N // 2 + (8 * np.sin(cols_i[0] / 9.0) + 2 * rng.normal(size=N).cumsum() * 0.05)).astype(int).clip(0, N - 1)
for c in range(N):
    road[r_line[c], c] = True
c_line = (N // 3 + (6 * np.sin(rows_i[:, 0] / 7.0 + 1.3))).astype(int).clip(0, N - 1)
for r in range(N):
    road[r, c_line[r]] = True
settle = np.zeros((N, N), bool)
for _ in range(3):
    r0, c0 = rng.integers(6, N - 9), rng.integers(6, N - 9)
    settle[r0:r0 + 3, c0:c0 + 3] = True
nonfuel = water | road | settle

FUEL = {0: "non_fuel", 1: "grass", 2: "shrub", 3: "mixed_forest", 4: "dense_forest", 5: "plantation"}
fuel = np.where(veg_noise < 0.30, 1, np.where(veg_noise < 0.50, 2, np.where(veg_noise < 0.75, 3, 4)))
fuel = np.where(plant_noise > 0.78, 5, fuel)
fuel[nonfuel] = 0
ros_factor = np.array([0.0, 1.0, 0.8, 0.6, 0.45, 0.9])
base_dur = np.array([0, 3, 5, 8, 12, 10])
load_kgm2 = np.array([0.0, 0.3, 0.8, 1.5, 2.5, 2.0])
veg_density = np.clip(np.array([0, 0.30, 0.50, 0.70, 0.90, 0.75])[fuel] + rng.normal(0, 0.06, (N, N)), 0, 1)
veg_density[nonfuel] = 0
canopy = np.clip(np.array([0, 0.0, 0.10, 0.55, 0.85, 0.70])[fuel] + rng.normal(0, 0.05, (N, N)), 0, 1)
canopy[nonfuel] = 0
base_moist = np.clip(8 + 22 * wet + rng.normal(0, 1.5, (N, N)), 5, 35)

def dist_to(mask):
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return np.full((N, N), 9999.0)
    rr, cc = rows_i.ravel(), cols_i.ravel()
    d = np.sqrt((rr[:, None] - pts[None, :, 0]) ** 2 + (cc[:, None] - pts[None, :, 1]) ** 2).min(1)
    return (d * CELL).reshape(N, N)

d_road, d_settle = dist_to(road), dist_to(settle)
asset = np.where(settle, 100.0, np.where(fuel == 5, 8.0, np.where(fuel > 0, 2.0, 0.0)))

cell_id = (rows_i * N + cols_i).ravel()
static = pd.DataFrame({
    "cell_id": cell_id, "row": rows_i.ravel(), "col": cols_i.ravel(),
    "x_m": (cols_i.ravel() * CELL + CELL / 2), "y_m": ((N - 1 - rows_i.ravel()) * CELL + CELL / 2),
    "elevation_m": elev.ravel().round(1), "slope_deg": slope.ravel().round(2), "aspect_deg": aspect.ravel().round(1),
    "fuel_type_code": fuel.ravel(), "fuel_type": [FUEL[k] for k in fuel.ravel()],
    "vegetation_density": veg_density.ravel().round(3), "canopy_cover": canopy.ravel().round(3),
    "fuel_load_kg_m2": (load_kgm2[fuel] * (0.8 + 0.4 * veg_density)).ravel().round(3),
    "base_moisture_pct": base_moist.ravel().round(1),
    "is_water": water.ravel().astype(int), "is_road": road.ravel().astype(int), "is_settlement": settle.ravel().astype(int),
    "dist_to_road_m": d_road.ravel().round(0), "dist_to_settlement_m": d_settle.ravel().round(0),
    "asset_value": asset.ravel(),
})
static.to_csv(f"{OUT}/data/static_layers.csv", index=False)

# ---------------------------------------------------------------- weather scenarios (10-minute)
def emc(rh, t_c):                                    # equilibrium moisture content (Simard-type, %)
    tf = t_c * 9 / 5 + 32
    return np.where(rh < 10, 0.03229 + 0.281073 * rh - 0.000578 * rh * tf,
           np.where(rh < 50, 2.22749 + 0.160107 * rh - 0.01478 * tf,
                    21.0606 + 0.005565 * rh ** 2 - 0.00035 * rh * tf - 0.483199 * rh))

SCEN = {
 "S1": dict(name="calm_moderate",  tmean=27, rh=45, ws=3.0, wd=270, shift=None, rain=None, gust=0.15),
 "S2": dict(name="dry_windy",      tmean=30, rh=28, ws=7.0, wd=225, shift=None, rain=None, gust=0.25),
 "S3": dict(name="wind_shift",     tmean=29, rh=35, ws=5.0, wd=270, shift=(70, 90), rain=None, gust=0.20),
 "S4": dict(name="hot_dry_gusty",  tmean=34, rh=20, ws=6.0, wd=300, shift=None, rain=None, gust=0.40),
 "S5": dict(name="light_rain",     tmean=24, rh=55, ws=4.0, wd=250, shift=None, rain=(60, 85), gust=0.15),
}
wrows = []
t0 = pd.Timestamp("2026-03-01 00:00")
for si, (sid, p) in enumerate(SCEN.items()):
    steps = np.arange(STEPS_DAY)
    hour = steps * DT_MIN / 60.0
    temp = p["tmean"] + 6 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.3, STEPS_DAY)
    rh = np.clip(p["rh"] - 18 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 1.5, STEPS_DAY), 8, 98)
    ws = np.clip(p["ws"] * (1 + 0.35 * np.sin((hour - 10) / 24 * 2 * np.pi)) * (1 + p["gust"] * rng.normal(0, 1, STEPS_DAY)), 0.3, 18)
    wd = np.full(STEPS_DAY, float(p["wd"])) + rng.normal(0, 6, STEPS_DAY)
    precip = np.zeros(STEPS_DAY)
    if p["shift"]:
        s_at, dlt = p["shift"]; wd[s_at:] += dlt
    if p["rain"]:
        a, b = p["rain"]; precip[a:b] = rng.uniform(0.2, 1.2, b - a); rh[a:b + 12] = np.clip(rh[a:b + 12] + 25, 0, 98)
    wd = wd % 360
    e = emc(rh, temp)
    dead = np.zeros(STEPS_DAY); dead[0] = e[0]
    for i in range(1, STEPS_DAY):
        dead[i] = dead[i - 1] + (e[i] - dead[i - 1]) * (1 - math.exp(-DT_MIN / 60)) + 0.8 * precip[i]
    dead = np.clip(dead, 2, 35)
    for i in range(STEPS_DAY):
        wrows.append((sid, p["name"], i, (t0 + pd.Timedelta(days=si, minutes=DT_MIN * i)).strftime("%Y-%m-%d %H:%M"),
                      round(temp[i], 2), round(rh[i], 1), round(ws[i], 2), round(wd[i], 1), round(precip[i], 2), round(dead[i], 2)))
weather = pd.DataFrame(wrows, columns=["scenario_id", "scenario_name", "step", "timestamp", "temperature_c",
        "relative_humidity_pct", "wind_speed_ms", "wind_direction_from_deg", "precipitation_mm_10min", "dead_fuel_moisture_pct"])
weather.to_csv(f"{OUT}/data/weather_scenarios.csv", index=False)
W = {sid: weather[weather.scenario_id == sid].reset_index(drop=True) for sid in SCEN}

# ---------------------------------------------------------------- CA fire simulator (used to label events)
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
def shift(a, dr, dc, fill):
    out = np.full_like(a, fill)
    out[max(dr, 0):N + min(dr, 0), max(dc, 0):N + min(dc, 0)] = a[max(-dr, 0):N + min(-dr, 0), max(-dc, 0):N + min(-dc, 0)]
    return out
P0 = 0.11
def simulate(wdf, start, ign_cells, max_steps=96):
    state = np.zeros((N, N), np.int8); timer = np.zeros((N, N), int)
    ign_step = np.full((N, N), -1); end_step = np.full((N, N), -1)
    dur = np.clip(np.round(base_dur[fuel] * rng.uniform(0.8, 1.2, (N, N))), 2, 16).astype(int)
    for (r, c) in ign_cells:
        state[r, c] = 1; timer[r, c] = dur[r, c]; ign_step[r, c] = 0
    for t in range(max_steps):
        burning = state == 1
        if not burning.any():
            break
        w = wdf.iloc[(start + t) % STEPS_DAY]
        ws, wd_to = w.wind_speed_ms, (w.wind_direction_from_deg + 180) % 360
        mfac = np.clip(1 - (0.6 * w.dead_fuel_moisture_pct + 0.4 * base_moist) / 30, 0, 1)
        p_base = P0 * ros_factor[fuel] * (0.5 + 0.5 * veg_density) * mfac * (0.3 if w.precipitation_mm_10min > 0 else 1.0)
        survive = np.ones((N, N))
        for dr, dc in DIRS:
            src = shift(burning, dr, dc, False)
            src_e = shift(elev, dr, dc, 0.0)
            dist = CELL * math.hypot(dr, dc)
            bearing = math.degrees(math.atan2(dc, -dr)) % 360
            wf = math.exp(0.12 * ws * math.cos(math.radians(bearing - wd_to)))
            sf = np.clip(np.exp(3.0 * (elev - src_e) / dist), 0.3, 3.0)
            p = np.clip(p_base * wf * sf * (CELL / dist), 0, 0.95) * src
            survive *= (1 - p)
        new = (state == 0) & (rng.random((N, N)) < 1 - survive)
        timer[burning] -= 1
        done = burning & (timer <= 0)
        state[done] = 2; end_step[done] = t + 1
        state[new] = 1; timer[new] = dur[new]; ign_step[new] = t + 1
    return ign_step, end_step, state

fuel_cells = np.argwhere(fuel > 0)
ev_rows, burn_rows = [], []
sids = list(SCEN.keys())
for ev in range(args.events):
    sid = sids[ev % len(sids)] if ev < len(sids) * 4 else rng.choice(sids)
    start = int(rng.integers(0, STEPS_DAY))
    k = int(rng.integers(1, 4))
    cells = [tuple(fuel_cells[i]) for i in rng.choice(len(fuel_cells), k, replace=False)]
    ign, end, st = simulate(W[sid], start, cells)
    burned = ign >= 0
    ev_rows.append(dict(event_id=f"E{ev + 1:03d}", weather_scenario=sid, start_step=start, n_ignitions=k,
        ignition_cells=";".join(str(r * N + c) for r, c in cells), burned_cells=int(burned.sum()),
        burned_area_ha=float(burned.sum()), duration_steps=int(end.max()), duration_hours=round(end.max() * DT_MIN / 60, 2),
        asset_cells_burned=int((burned & settle).sum()), max_spread_cells_per_step=int(np.bincount(ign[burned]).max())))
    rr, cc = np.where(burned)
    for r, c in zip(rr, cc):
        burn_rows.append((f"E{ev + 1:03d}", r * N + c, int(ign[r, c]), int(end[r, c])))
pd.DataFrame(ev_rows).to_csv(f"{OUT}/data/fire_events.csv", index=False)
pd.DataFrame(burn_rows, columns=["event_id", "cell_id", "ignition_step", "burnout_step"]).to_csv(f"{OUT}/data/fire_event_burn_maps.csv", index=False)

# ---------------------------------------------------------------- ignition-probability training table
n = args.ign_rows
cs = rng.integers(0, N * N, n); ss = rng.choice(sids, n); st_ = rng.integers(0, STEPS_DAY, n)
wsel = weather.set_index(["scenario_id", "step"])
wv = wsel.loc[list(zip(ss, st_))].reset_index()
sv = static.iloc[cs].reset_index(drop=True)
human = 1 / (1 + sv.dist_to_road_m.values / 300 + 0.0) * 0.6 + 1 / (1 + sv.dist_to_settlement_m.values / 400) * 0.4
lightning = (rng.random(n) < 0.03).astype(int)
dry_fuel = sv.fuel_type_code.isin([1, 2, 5]).values.astype(float)
z = (-6.4 + 0.08 * (wv.temperature_c - 25) - 0.045 * (wv.relative_humidity_pct - 45) + 0.14 * (wv.wind_speed_ms - 4)
     - 0.13 * (wv.dead_fuel_moisture_pct - 12) + 0.9 * dry_fuel + 1.0 * sv.vegetation_density + 1.1 * human + 1.5 * lightning
     + rng.normal(0, 0.5, n))
z = np.where(sv.fuel_type_code.values == 0, -12, z)
prob = 1 / (1 + np.exp(-z))
ign_df = pd.DataFrame({
    "sample_id": np.arange(n), "cell_id": cs, "scenario_id": ss, "step": st_,
    "elevation_m": sv.elevation_m, "slope_deg": sv.slope_deg, "aspect_deg": sv.aspect_deg,
    "fuel_type_code": sv.fuel_type_code, "vegetation_density": sv.vegetation_density, "base_moisture_pct": sv.base_moisture_pct,
    "dist_to_road_m": sv.dist_to_road_m, "dist_to_settlement_m": sv.dist_to_settlement_m,
    "temperature_c": wv.temperature_c, "relative_humidity_pct": wv.relative_humidity_pct, "wind_speed_ms": wv.wind_speed_ms,
    "wind_direction_from_deg": wv.wind_direction_from_deg, "dead_fuel_moisture_pct": wv.dead_fuel_moisture_pct,
    "lightning_flag": lightning, "human_access_index": human.round(3)})
ign_df["ignition"] = (rng.random(n) < prob).astype(int)
ign_df.to_csv(f"{OUT}/data/ignition_training.csv", index=False)

# ---------------------------------------------------------------- firefighting units (assumed constraints)
road_cells = np.argwhere(road)
def near_road(i): return road_cells[int(i)]
units = pd.DataFrame([
 ("U1", "ground_crew", 0.4, 100, 1, 0.35, 12, 4), ("U2", "ground_crew", 0.4, 100, 1, 0.35, 12, 4), ("U3", "ground_crew", 0.4, 100, 1, 0.35, 12, 4),
 ("U4", "fire_engine", 1.2, 2000, 1, 0.50, 9, 3), ("U5", "fire_engine", 1.2, 2000, 1, 0.50, 9, 3),
 ("U6", "helicopter", 6.0, 1500, 2, 0.70, 3, 6)],
 columns=["unit_id", "unit_type", "speed_cells_per_step", "water_capacity_litres", "suppression_radius_cells",
          "suppression_prob_per_burning_cell", "max_active_steps", "cooldown_steps"])
base_idx = rng.choice(len(road_cells), len(units), replace=False)
units["start_row"] = [int(road_cells[i][0]) for i in base_idx]; units["start_col"] = [int(road_cells[i][1]) for i in base_idx]
units["road_bound"] = units.unit_type.eq("fire_engine").astype(int)
units.to_csv(f"{OUT}/data/firefighting_units.csv", index=False)

# ---------------------------------------------------------------- messy (raw) variants for preprocessing practice
def messy_static(df):
    d = df[["cell_id", "row", "col", "elevation_m", "slope_deg", "aspect_deg", "fuel_type", "vegetation_density", "base_moisture_pct"]].copy()
    d["fuel_type"] = d.fuel_type.map(lambda s: rng.choice([s, s.upper(), s.capitalize(), s.replace("_", " ")]))
    d.loc[rng.random(len(d)) < 0.01, "fuel_type"] = "unknown"
    pct = rng.random(len(d)) < 0.20
    d.loc[pct, "vegetation_density"] = (d.loc[pct, "vegetation_density"] * 100).round(1)
    for col, miss in [("elevation_m", 0.02), ("slope_deg", 0.015), ("base_moisture_pct", 0.02)]:
        d.loc[rng.random(len(d)) < miss, col] = np.nan
    d.loc[rng.random(len(d)) < 0.01, "elevation_m"] = -9999
    d.loc[rng.random(len(d)) < 0.005, "slope_deg"] = 999
    d = pd.concat([d, d.sample(frac=0.015, random_state=args.seed)]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    return d
def messy_weather(df):
    d = df[["scenario_id", "step", "timestamp", "temperature_c", "relative_humidity_pct", "wind_speed_ms", "wind_direction_from_deg", "precipitation_mm_10min"]].copy()
    d["temp_unit"] = "C"; d["wind_unit"] = "ms"
    f = rng.random(len(d)) < 0.10; d.loc[f, "temperature_c"] = (d.loc[f, "temperature_c"] * 9 / 5 + 32).round(2); d.loc[f, "temp_unit"] = "F"
    k = rng.random(len(d)) < 0.15; d.loc[k, "wind_speed_ms"] = (d.loc[k, "wind_speed_ms"] * 3.6).round(2); d.loc[k, "wind_unit"] = "kmh"
    m = rng.random(len(d)) < 0.05; d.loc[m, "wind_speed_ms"] = (d.loc[m, "wind_speed_ms"] * 2.23694).round(2); d.loc[m, "wind_unit"] = "mph"
    d = d.rename(columns={"temperature_c": "temperature", "wind_speed_ms": "wind_speed"})
    d.loc[rng.random(len(d)) < 0.01, "relative_humidity_pct"] = rng.choice([105.0, -3.0, 130.0])
    for col in ["temperature", "wind_speed", "relative_humidity_pct", "wind_direction_from_deg"]:
        d.loc[rng.random(len(d)) < 0.03, col] = np.nan
    alt = rng.random(len(d)) < 0.30
    d.loc[alt, "timestamp"] = pd.to_datetime(d.loc[alt, "timestamp"]).dt.strftime("%d/%m/%Y %H:%M")
    d["wind_direction_from_deg"] = d.wind_direction_from_deg.astype(object)
    d.loc[rng.random(len(d)) < 0.01, "wind_direction_from_deg"] = "NW"
    d = pd.concat([d, d.sample(frac=0.02, random_state=args.seed)]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    return d
messy_static(static).to_csv(f"{OUT}/raw_messy/static_layers_raw.csv", index=False)
messy_weather(weather).to_csv(f"{OUT}/raw_messy/weather_scenarios_raw.csv", index=False)

# ---------------------------------------------------------------- summary
ev = pd.DataFrame(ev_rows)
print("slope deg: mean %.1f p95 %.1f max %.1f" % (slope.mean(), np.percentile(slope, 95), slope.max()))
print("fuel counts:", {FUEL[k]: int((fuel == k).sum()) for k in FUEL})
print("events burned_area_ha by scenario:\n", ev.groupby("weather_scenario").burned_area_ha.describe()[["mean", "50%", "min", "max"]])
print("ignition positive rate: %.3f" % ign_df.ignition.mean())
