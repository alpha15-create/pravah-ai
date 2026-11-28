import pandas as pd
BASE_COLS = ["water_level_m", "capacity_percent", "rainfall_mm", "inflow_cumecs",
             "outflow_cumecs", "previous_level_m"]
FEATURES = BASE_COLS + ["level_change_m", "net_flow_cumecs"]
HORIZONS = (6, 12, 24, 48)
 
 
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["level_change_m"] = out["water_level_m"] - out["previous_level_m"]
    out["net_flow_cumecs"] = out["inflow_cumecs"] - out["outflow_cumecs"]
    return out