"""Module 2 - train Random Forest forecasters (6/12/24/48 h) on the synthetic CSV.
 
Chronological split: first 70% train, next 15% validation (used for the uncertainty band),
last 15% test. No shuffling, so no future leakage.
Models predict the CHANGE in level; baseline = persistence (level stays the same).
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from features import FEATURES, HORIZONS, add_features
 
df = add_features(pd.read_csv("data/dam_demo_data.csv"))
n = len(df)
i1, i2 = int(n * 0.70), int(n * 0.85)
tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
print(f"rows train/val/test = {len(tr)}/{len(va)}/{len(te)}")
 
bundle = {"features": FEATURES, "models": {}, "band": {}, "metrics": {}}
for h in HORIZONS:
    tgt = f"level_{h}h_later_m"
    m = RandomForestRegressor(n_estimators=100, min_samples_leaf=25, max_features=0.7,
                              n_jobs=-1, random_state=42)
    m.fit(tr[FEATURES], tr[tgt] - tr["water_level_m"])
    pred = lambda d: d["water_level_m"].values + m.predict(d[FEATURES])
    base = lambda d: d["water_level_m"].values
    hi = te["water_level_m"] >= 98
    res_va = va[tgt].values - pred(va)
    bundle["models"][h] = m
    bundle["band"][h] = [float(np.quantile(res_va, 0.10)), float(np.quantile(res_va, 0.90))]
    met = {
        "mae_model_m": float(mean_absolute_error(te[tgt], pred(te))),
        "mae_persistence_m": float(mean_absolute_error(te[tgt], base(te))),
        "mae_model_high_level_m": float(mean_absolute_error(te[tgt][hi], pred(te)[hi])),
        "mae_persistence_high_level_m": float(mean_absolute_error(te[tgt][hi], base(te)[hi])),
        "band_80pct_coverage_test": float(np.mean(
            (te[tgt].values >= pred(te) + bundle["band"][h][0]) &
            (te[tgt].values <= pred(te) + bundle["band"][h][1]))),
    }
    met["improvement_pct"] = 100 * (1 - met["mae_model_m"] / met["mae_persistence_m"])
    bundle["metrics"][h] = met
    print(f"{h:>2}h  MAE model {met['mae_model_m']:.3f} m | persistence {met['mae_persistence_m']:.3f} m "
          f"({met['improvement_pct']:.0f}% better) | high-level rows {met['mae_model_high_level_m']:.3f} vs "
          f"{met['mae_persistence_high_level_m']:.3f} | 80% band coverage {met['band_80pct_coverage_test']:.2f}")
 
bundle["note"] = "Trained on SIMULATED data only. Not for real dam operations."
joblib.dump(bundle, "models/water_level_model.pkl", compress=3)
json.dump({str(k): v for k, v in bundle["metrics"].items()}, open("models/metrics.json", "w"), indent=2)
imp = sorted(zip(FEATURES, bundle["models"][6].feature_importances_), key=lambda x: -x[1])
print("6h feature importance:", [(f, round(v, 3)) for f, v in imp])
 
