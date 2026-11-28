"""Modules 3 and 4 - risk classification and downstream safety assessment.
 
All thresholds are ILLUSTRATIVE (they mirror the dashboard's practice dam). Real limits must come
from the dam's approved operating rules and be signed off by a qualified engineer.
"""
DEFAULT_LEVELS = {"warn": 98.0, "frl": 100.0, "danger": 101.5}
DEFAULT_DOWNSTREAM = {"base": 300.0, "ds_warn": 900.0, "ds_flood": 1200.0,
                      "towns": [{"name": "Town A", "hrs": 2}, {"name": "Town B", "hrs": 4},
                                {"name": "Town C", "hrs": 7}]}
STATUSES = ["Safe", "Watch", "Unsafe", "Danger"]
MEANING = {
    "Safe": "Within the defined operating range.",
    "Watch": "Conditions require closer monitoring.",
    "Unsafe": "An operating limit or risk threshold may be approached.",
    "Danger": "Critical conditions require urgent operator review.",
}
# Forecasts beyond 12 h are much less accurate, so they can only raise the status to Watch.
SHORT_H = (6, 12)
 
 
def classify(level, forecasts, levels=None, rise_per_h=0.0):
    """forecasts: {horizon_h: {"mid":..,"high":..}}. Returns (status, reasons)."""
    L = {**DEFAULT_LEVELS, **(levels or {})}
    rank, reasons = 0, []
 
    def bump(r, why):
        nonlocal rank
        rank = max(rank, r)
        reasons.append(why)
 
    for name, r in (("danger", 3), ("frl", 2), ("warn", 1)):
        if level >= L[name]:
            bump(r, f"Current level {level:.2f} m is at or above the {name} line ({L[name]:g} m).")
            break
    for h in SHORT_H:
        f = forecasts[h]
        for name, r in (("danger", 3), ("frl", 2), ("warn", 1)):
            if f["mid"] >= L[name]:
                bump(r, f"Forecast in {h} h is {f['mid']:.2f} m, at or above the {name} line ({L[name]:g} m).")
                break
    for h in (24, 48):
        f = forecasts[h]
        if f["mid"] >= L["warn"]:
            bump(1, f"Longer-range forecast in {h} h is {f['mid']:.2f} m, above the warning line "
                    f"({L['warn']:g} m). Long-range forecasts are less accurate.")
    # Uncertainty: upper edge of the 6 h band reaching a higher line is worth noting
    up = forecasts[6]["high"]
    for name, r in (("danger", 3), ("frl", 2)):
        if up >= L[name] > forecasts[6]["mid"]:
            reasons.append(f"The upper end of the 6 h forecast range ({up:.2f} m) reaches the {name} line.")
            rank = max(rank, min(r, 1 + 1))  # an uncertainty edge alone never goes past Unsafe
            break
    if rise_per_h >= 0.1:
        reasons.append(f"Level is rising by about {rise_per_h:.2f} m per hour.")
    if not reasons:
        reasons.append("Level and short-range forecast are below the warning line.")
    return STATUSES[rank], reasons
 
 
def downstream(outflow, cfg=None):
    """Same town-flow formula as dashboard.html: BASE*(1+0.3i) + outflow*(1-0.08i).
    Assumes the CURRENT outflow continues; the travel delay says when it arrives."""
    c = {**DEFAULT_DOWNSTREAM, **(cfg or {})}
    out, worst = [], 0
    for i, t in enumerate(c["towns"][:3]):
        q = c["base"] * (1 + 0.3 * i) + outflow * (1 - 0.08 * i)
        st = 2 if q >= c["ds_flood"] else 1 if q >= c["ds_warn"] else 0
        worst = max(worst, st)
        out.append({"name": t.get("name", f"Town {i + 1}"), "arrival_in_h": t.get("hrs"),
                    "estimated_flow_cumecs": round(q, 1),
                    "status": ["Normal", "Warning", "Flood risk"][st]})
    return {"towns": out, "worst": ["Normal", "Warning", "Flood risk"][worst],
            "assumption": "Current outflow is assumed to continue. Flows are estimates."}
 