"""Locked evidence bundles for WP2 (and the evidence format reused by WP3 tools).

A bundle describes one case window of one load in one building with numbers
only: observed load, P10/P50/P90, z, detected events, the HVAC signals that
changed most compared with the previous week, and a top-k SHAP summary. It
never contains the case's stratum (injected fault / normal / false alarm), the
fault name, or the BOPTEST case name; `context_builder.check_leaks` is run on
every bundle.

Time labels use the BOPTEST calendar (day 0 = Monday) and the START of each
hour, written without a year ("Feb 19 06:00, Tue") so they cannot be confused
with a real calendar year.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from context_builder import check_leaks

SECONDS_PER_DAY, SECONDS_PER_HOUR = 86400, 3600
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_START = pd.date_range("2025-01-01", periods=12, freq="MS")   # 365-day calendar, no leap day


def time_label(sim_time_s):
    t0 = int(sim_time_s) - SECONDS_PER_HOUR                    # start of the hour
    day = t0 // SECONDS_PER_DAY
    hour = t0 // SECONDS_PER_HOUR % 24
    doy = day % 365
    date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(doy))
    return f"{date.strftime('%b %d')} {hour:02d}:00, {WEEKDAYS[day % 7]}"


def hvac_signal_changes(df, rows, signal_cols, units, top_n=8):
    """Signals whose window mean differs most (in baseline std units) from the
    same hours of the 7 days before the window."""
    rows = np.asarray(rows)
    base_rows = np.arange(rows[0] - 168, rows[0])
    base_rows = base_rows[np.isin(base_rows % 24, rows % 24)]
    base_rows = base_rows[base_rows >= 0]
    out = []
    for c in signal_cols:
        w, b = df[c].to_numpy()[rows], df[c].to_numpy()[base_rows]
        if np.isnan(w).all() or np.isnan(b).all():
            continue
        score = abs(np.nanmean(w) - np.nanmean(b)) / (np.nanstd(b) + 1e-6)
        out.append((score, c, np.nanmean(w), np.nanmean(b), np.nanmin(w), np.nanmax(w)))
    out.sort(reverse=True)
    return [{"signal": c, "unit": units.get(c), "window_mean": round(float(m), 3),
             "previous_week_same_hours_mean": round(float(bm), 3),
             "window_min": round(float(lo), 3), "window_max": round(float(hi), 3)}
            for _, c, m, bm, lo, hi in out[:top_n]]


def build_bundle(*, building_alias, load, df, rows, y, P, z, events, shap_top, signal_cols, units,
                 detection_params, load_unit="kW"):
    """rows: positional row numbers of the window (consecutive). P: (n_rows, 3) for these rows."""
    rows = np.asarray(rows)
    times = [time_label(t) for t in df["sim_time_s"].to_numpy()[rows]]
    hourly = [{"time": t, "observed": round(float(o), 3), "p10": round(float(a), 3),
               "p50": round(float(b), 3), "p90": round(float(c), 3), "z": round(float(zz), 2)}
              for t, o, (a, b, c), zz in zip(times, y, P, z)]
    ev = [{"start": times[s], "end": times[e - 1], "duration_h": int(e - s),
           "max_abs_z": round(float(np.max(np.abs(z[s:e]))), 2),
           "mean_deviation_from_p50": round(float(np.mean(y[s:e] - P[s:e, 1])), 3)} for s, e in events]
    t_out = df["outdoor_temperature_c"].to_numpy()[rows]
    bundle = {
        "building": building_alias,
        "load": load,
        "unit": load_unit,
        "window": {"start": times[0], "end": times[-1], "hours": len(rows)},
        "summary": {
            "observed_energy_kwh": round(float(np.sum(y)), 1),
            "expected_energy_kwh_p50": round(float(np.sum(P[:, 1])), 1),
            "hours_outside_p10_p90": int(np.sum((y < P[:, 0]) | (y > P[:, 2]))),
            "max_abs_z": round(float(np.max(np.abs(z))), 2),
            "outdoor_temperature_c": {"mean": round(float(t_out.mean()), 1),
                                      "min": round(float(t_out.min()), 1), "max": round(float(t_out.max()), 1)},
        },
        "detection": {"rule": detection_params, "events": ev},
        "hourly": hourly,
        "hvac_signals": hvac_signal_changes(df, rows, signal_cols, units),
        "shap_top_features_for_p50": shap_top,
    }
    check_leaks(bundle)
    bundle["bundle_hash"] = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()[:16]
    return bundle
