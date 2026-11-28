import math
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from features import BASE_COLS, add_features
from risk import MEANING, classify, downstream
 
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = joblib.load(os.path.join(HERE, "models", "water_level_model.pkl"))
TRAIN_RANGE = (92.0, 104.5)   # level range seen in training (practice dam)
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="")
 
LIMITS = {"water_level_m": (0, 2000), "capacity_percent": (0, 300), "rainfall_mm": (0, 500),
          "inflow_cumecs": (0, 200000), "outflow_cumecs": (0, 200000), "previous_level_m": (0, 2000)}
 
 
@app.after_request
def cors(r):  # lets dashboard.html work when opened from another local origin
    r.headers["Access-Control-Allow-Origin"] = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return r
 
 
def err(msg, code=400):
    return jsonify({"error": msg}), code
 
 
def num(d, k):
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"'{k}' must be a number")
    lo, hi = LIMITS[k]
    if not lo <= v <= hi:
        raise ValueError(f"'{k}' is outside the allowed range {lo} to {hi}")
    return float(v)
 
 
@app.get("/api/health")
def health():
    return jsonify({"ok": True, "data_source": "simulated", "horizons_h": sorted(BUNDLE["models"]),
                    "metrics": BUNDLE["metrics"]})
 
 
@app.post("/api/predict")
def predict():
    d = request.get_json(silent=True)
    if not isinstance(d, dict):
        return err("Send a JSON object.")
    d = dict(d)
    cfg = d.get("config") if isinstance(d.get("config"), dict) else {}
    if "capacity_percent" not in d and isinstance(d.get("water_level_m"), (int, float)) and not isinstance(d.get("water_level_m"), bool):   # optional: derive from level
        bed, frl = cfg.get("bed", 88.0), cfg.get("frl", 100.0)
        if isinstance(bed, (int, float)) and isinstance(frl, (int, float)) and frl > bed:
            d["capacity_percent"] = 100 * (d["water_level_m"] - bed) / (frl - bed)
    try:
        x = {k: num(d, k) for k in BASE_COLS}
    except ValueError as e:
        return err(str(e))
    row = add_features(pd.DataFrame([x]))[BUNDLE["features"]]
    fc = {}
    for h, m in sorted(BUNDLE["models"].items()):
        mid = x["water_level_m"] + float(m.predict(row)[0])
        lo, hi = BUNDLE["band"][h]
        fc[h] = {"mid": mid, "low": mid + lo, "high": mid + hi}
    levels = {k: cfg[k] for k in ("warn", "frl", "danger") if isinstance(cfg.get(k), (int, float))}
    rise = x["water_level_m"] - x["previous_level_m"]
    status, reasons = classify(x["water_level_m"], fc, levels, rise)
    ds_cfg = {k: cfg[k] for k in ("base", "ds_warn", "ds_flood") if isinstance(cfg.get(k), (int, float))}
    if isinstance(cfg.get("towns"), list) and cfg["towns"]:
        ds_cfg["towns"] = [t for t in cfg["towns"] if isinstance(t, dict)][:3]
    ds = downstream(x["outflow_cumecs"], ds_cfg)
    warnings = []
    if not TRAIN_RANGE[0] <= x["water_level_m"] <= TRAIN_RANGE[1]:
        warnings.append("Level is outside the range the model was trained on (practice dam, "
                        f"{TRAIN_RANGE[0]}-{TRAIN_RANGE[1]} m). Treat the forecast as unreliable.")
    if ds["worst"] != "Normal" and status == "Safe":
        reasons.append(f"Downstream flow estimate is '{ds['worst']}' at the current outflow.")
    r1 = lambda v: round(v, 2)
    return jsonify({
        "predicted_level_6h_m": r1(fc[6]["mid"]),
        "forecast": {f"{h}h": {"level_m": r1(v["mid"]), "low_m": r1(v["low"]), "high_m": r1(v["high"])}
                     for h, v in fc.items()},
        "forecast_note": "low/high is an empirical 10-90% range from validation data (about 74% "
                         "coverage on test data). 24-48 h forecasts are much less accurate.",
        "risk_status": status,
        "risk_meaning": MEANING[status],
        "risk_reasons": reasons,
        "downstream": ds,
        "warnings": warnings,
        "data_source": "simulated",
        "requires_operator_review": True,
        "disclaimer": "Simulated demo model. Not for real dam operations. Thresholds are illustrative "
                      "and must be approved by a qualified engineer.",
    })
 
 
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")
 
 
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
 