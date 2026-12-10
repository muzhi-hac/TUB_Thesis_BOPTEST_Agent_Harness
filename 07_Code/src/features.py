"""Building-agnostic feature construction for the WP1 base models.

Inputs follow the proposal: weather, 6 h / 24 h rolling means of outdoor
temperature (thermal inertia), schedule signals (occupancy, setpoints) and
time of day. No load lags (they would absorb sustained faults) and no HVAC
sensor/actuator signals (they are consequences of the load, used later as
diagnostic evidence). No building or zone names appear here: zone columns are
found by prefix, so the same code works for 1 or 5 zones.
"""
import pandas as pd

WEATHER = {
    "T_out": "outdoor_temperature_c",
    "solar": "global_horizontal_solar_w_m2",
    "rh": "outdoor_relative_humidity_pct",
    "wind": "wind_speed_m_s",
}
LOAD_CANDIDATES = ["heating_kw", "cooling_kw", "hvac_electric_kw"]
SECONDS_PER_HOUR = 3600


def _zone_columns(df, prefix):
    return [c for c in df.columns if c.startswith(prefix + "[")]


def build_features(df):
    """Return a feature DataFrame with the same index as df.

    Rolling means are trailing (past and current hour only), computed over the
    whole series, so they never look into the future. Weather and schedules
    are exogenous, so crossing split boundaries is not leakage.
    """
    f = pd.DataFrame(index=df.index)
    for name, col in WEATHER.items():
        f[name] = df[col]
    f["T_out_6h"] = df[WEATHER["T_out"]].rolling(6, min_periods=1).mean()
    f["T_out_24h"] = df[WEATHER["T_out"]].rolling(24, min_periods=1).mean()
    f["solar_6h"] = df[WEATHER["solar"]].rolling(6, min_periods=1).mean()
    # Hour of day at the START of the hour (rows are stamped at the end).
    f["hour"] = (df["sim_time_s"] - SECONDS_PER_HOUR) // SECONDS_PER_HOUR % 24
    f["occupancy"] = df[_zone_columns(df, "Occupancy")].sum(axis=1)
    f["heat_setpoint"] = df[_zone_columns(df, "LowerSetp")].mean(axis=1)
    f["cool_setpoint"] = df[_zone_columns(df, "UpperSetp")].mean(axis=1)
    return f


def available_loads(df, min_nonzero_share=0.01):
    """Load columns that exist, are not empty and are not (almost) always zero."""
    loads = []
    for c in LOAD_CANDIDATES:
        if c not in df.columns or df[c].isna().all():
            continue
        if (df[c].fillna(0).abs() > 0.01).mean() >= min_nonzero_share:
            loads.append(c)
    return loads
