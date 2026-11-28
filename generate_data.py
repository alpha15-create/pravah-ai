"""Module 1 - Synthetic data generator for Pravah AI.
 
Produces dam_demo_data.csv: one row per simulated hour for a FICTIONAL reservoir.
Water balance:  L[t+1] = L[t] + (Qin - Qout) * 3600 / AREA   (same as dashboard.html)
All values are SIMULATED. Never use for real dam operations.
"""
import argparse
import numpy as np
import pandas as pd
 
# Practice-dam defaults, mirroring dashboard.html / form.html
CFG = dict(bed=88.0, start=94.0, warn=98.0, frl=100.0, danger=101.5, mwl=102.5, top=103.0,
           area_m2=8e6, max_q=1500.0, base_q=200.0, spill_crest=100.0, spill_c=250.0)
HORIZONS = (6, 12, 24, 48)
 
 
def rainfall_series(n, rng):
    """Hourly rainfall with a monsoon season and storm events (mm/h)."""
    t = np.arange(n)
    day = (t // 24) % 365
    season = 0.15 + 0.85 * np.exp(-((day - 200) / 55.0) ** 2)  # peak ~ mid-July
    rain = np.zeros(n)
    i = 0
    while i < n:
        gap = rng.exponential(24 * 6 / (0.3 + 3 * season[min(i, n - 1)]))
        i += int(gap) + 1
        if i >= n:
            break
        dur = int(rng.integers(3, 30))
        peak = rng.gamma(2.0, 6.0) * (0.4 + season[i])
        shape = np.sin(np.linspace(0.05, np.pi - 0.05, dur)) ** 2
        seg = peak * shape * rng.uniform(0.6, 1.4, dur)
        rain[i:i + dur] += seg[: n - i]
    rain[rain < 0.3] = 0.0
    return np.round(rain, 2)
 
 
def inflow_series(rain, rng, cfg):
    """River inflow = slow baseflow + fast and slow rainfall responses (m3/s)."""
    n = len(rain)
    fast, slow, base = 0.0, 0.0, cfg["base_q"]
    q = np.zeros(n)
    wet = 0.0  # catchment wetness raises runoff coefficient
    for i in range(n):
        wet = 0.995 * wet + rain[i] * 0.02
        k = 1.0 + min(wet, 2.0)
        fast = fast * 0.80 + rain[i] * 9.0 * k
        slow = slow * 0.97 + rain[i] * 2.2 * k
        base = 0.999 * base + 0.001 * cfg["base_q"] * rng.uniform(0.7, 1.5)
        q[i] = base + fast + slow
    q *= rng.lognormal(0, 0.04, n)
    return np.round(np.clip(q, 50, 6000), 1)
 
 
def release(level, qin, prev_gate, cfg, rng):
    """Illustrative operator policy: open gates progressively once above START."""
    f = np.clip((level - cfg["start"]) / (cfg["frl"] - cfg["start"]), 0, 1) ** 1.3
    target = cfg["base_q"] * 0.8 + (cfg["max_q"] - cfg["base_q"] * 0.8) * f
    if level > cfg["warn"]:                       # operators also try to track inflow
        target = max(target, min(cfg["max_q"], 0.7 * qin))
    target *= rng.uniform(0.92, 1.08)
    step = cfg["max_q"] * 0.2                     # gates cannot jump instantly
    gate = float(np.clip(target, prev_gate - step, prev_gate + step))
    gate = float(np.clip(gate, 0, cfg["max_q"]))
    h = max(0.0, level - cfg["spill_crest"])
    spill = cfg["spill_c"] * h ** 1.5
    return gate + spill
 
 
def simulate(years=3, seed=7, cfg=CFG):
    rng = np.random.default_rng(seed)
    n = 24 * 365 * years
    rain = rainfall_series(n, rng)
    qin = inflow_series(rain, rng, cfg)
    level = np.zeros(n)
    qout = np.zeros(n)
    level[0] = rng.uniform(92, 95)
    gate = cfg["base_q"] * 0.8
    for i in range(n):
        qout[i] = release(level[i], qin[i], gate, cfg, rng)
        gate = min(qout[i], cfg["max_q"])
        if i + 1 < n:
            nxt = level[i] + (qin[i] - qout[i]) * 3600 / cfg["area_m2"]
            level[i + 1] = np.clip(nxt, cfg["bed"] + 0.5, cfg["top"] + 1.0)
    prev = np.r_[level[0], level[:-1]]
    cap = 100 * (level - cfg["bed"]) / (cfg["frl"] - cfg["bed"])   # % of live storage up to FRL
    df = pd.DataFrame({
        "water_level_m": level, "capacity_percent": cap, "rainfall_mm": rain,
        "inflow_cumecs": qin, "outflow_cumecs": qout, "previous_level_m": prev})
    for h in HORIZONS:
        df[f"level_{h}h_later_m"] = pd.Series(level).shift(-h)
    df = df.dropna().reset_index(drop=True)
    return df.round({"water_level_m": 3, "capacity_percent": 2, "outflow_cumecs": 1,
                     "previous_level_m": 3, **{f"level_{h}h_later_m": 3 for h in HORIZONS}})
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/dam_demo_data.csv")
    a = ap.parse_args()
    d = simulate(a.years, a.seed)
    d.to_csv(a.out, index=False)
    print(f"wrote {len(d)} rows -> {a.out}")
 