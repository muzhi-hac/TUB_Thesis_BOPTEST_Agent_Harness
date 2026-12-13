"""PROVISIONAL synthetic faults on the load series (proposal fallback).

Until the BOPTEST faulty runs exist, faults from docs/fault_injection_plan.md are
emulated as physically interpretable perturbations of the affected load inside
the planned windows (3 days at the start of a validation or test week). Model
inputs (weather, schedules) are NOT changed, exactly as in a real fault run.
Magnitudes are relative to s = 95th percentile of the load in active training
hours, so they scale between buildings. These results must be replaced by the
simulated faults; they only make the detection pipeline and k/d/g tuning testable.
"""
import numpy as np

# cycle_day ranges of the windows
VAL_DAYS, TEST_DAYS = (14, 17), (21, 24)
NIGHT_HOURS = set(range(19, 24)) | set(range(0, 6))

# id, building prefix, target load, kind, magnitude, (validation cycle, test cycle)
FAULTS = [
    ("O1", "office", "heating_kw", "offset", 0.30, (0, 12)),        # reheat valve stuck open
    ("O2", "office", "heating_kw", "scale", 0.30, (1, 11)),         # OA damper stuck open
    ("O3", "office", "heating_kw", "night_offset", 0.30, (11, 1)),  # night setback disabled
    ("O4", "office", "cooling_kw", "scale", -0.20, (6, 8)),         # supply-air setpoint +3 K
    ("R1", "residential", "heating_kw", "scale", 0.25, (0, 12)),    # zone setpoint +2 K
    ("R2", "residential", "heating_kw", "to_capacity", 1.0, (1, 11)),  # heat pump stuck at full
    ("R3", "residential", "heating_kw", "zero", 0.0, (11, 1)),      # heat pump failure
    ("R4", "residential", "heating_kw", "night_offset", 0.10, (10, 2)),  # setback disabled (hard case)
]


def fault_windows(building_prefix, load, y2_day):
    """Return {"val": [(fault_id, row_mask)], "test": [...]} for one building and load.
    y2_day: day index within year 2 for every row (negative for year 1)."""
    out = {"val": [], "test": []}
    for fid, b, target, kind, mag, (cv, ct) in FAULTS:
        if b != building_prefix or target != load:
            continue
        for split, cycle, (d0, d1) in (("val", cv, VAL_DAYS), ("test", ct, TEST_DAYS)):
            mask = (y2_day >= 28 * cycle + d0) & (y2_day < 28 * cycle + d1)
            out[split].append((fid, mask))
    return out


def inject(y, hour, building_prefix, load, y2_day, scale_ref, capacity):
    """Return a copy of y with all planned faults of this building/load applied."""
    y = np.asarray(y, dtype=float).copy()
    spec = {f[0]: f for f in FAULTS}
    for split in ("val", "test"):
        for fid, mask in fault_windows(building_prefix, load, y2_day)[split]:
            _, _, _, kind, mag, _ = spec[fid]
            if kind == "offset":
                y[mask] += mag * scale_ref
            elif kind == "scale":
                y[mask] *= 1 + mag
            elif kind == "night_offset":
                m = mask & np.isin(hour, list(NIGHT_HOURS))
                y[m] += mag * scale_ref
            elif kind == "to_capacity":
                y[mask] = np.maximum(y[mask], capacity)
            elif kind == "zero":
                y[mask] = 0.0
    return y
