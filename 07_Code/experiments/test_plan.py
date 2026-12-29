"""Proposed dates for the held-out fault simulations. Nothing is simulated here and no test-week data are read.

A cycle is eligible for a fault if the affected load was active (> 0.5 kW) for at least 24 h in the VALIDATION
week of the same cycle (fault-free run). Four eligible cycles are taken evenly spread over the year; the start day
within the test week (cycle day 21-24, so that 72 h + 24 h end by day 27) is drawn with a fixed seed.
Status: proposal. Fault list and dates need the supervisor's agreement before anything is simulated.
Usage: python 07_Code/experiments/test_plan.py --out 07_Code/wp1/test_plan.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src")]
from causes import LABEL_OF  # noqa: E402
from splits import make_split_labels  # noqa: E402

AFFECTED = {"O1": "heating_kw", "O3": "heating_kw", "O4": "cooling_kw", "O5": "cooling_kw", "O6": "hvac_electric_kw",
            "R1": "heating_kw", "R3": "heating_kw", "R4": "heating_kw", "R5": "heating_kw"}
N, MIN_ACTIVE_H, ACTIVE_KW = 4, 24, 0.5


def plan():
    rng, rows, data = np.random.default_rng(20261225), [], {}
    for fault, load in AFFECTED.items():
        building = "office" if fault[0] == "O" else "residential"
        if building not in data:
            df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")), usecols=lambda c: c == "sim_time_s" or c.endswith("_kw"))
            val = df[(make_split_labels(df.sim_time_s) == "val").to_numpy()]
            data[building] = val.assign(cycle=((val.sim_time_s - 3600) // 86400 - 365) // 28)
        active = (data[building].set_index("cycle")[load] > ACTIVE_KW).groupby("cycle").sum()
        ok = active.index[active >= MIN_ACTIVE_H].to_numpy()
        for c in ok[np.unique(np.linspace(0, len(ok) - 1, N).round().astype(int))]:
            day = 365 + 28 * int(c) + int(rng.integers(21, 25))
            rows.append(dict(fault=fault, cause=LABEL_OF[fault], building=building, cycle=int(c), cycle_day=(day - 365) % 28, start_s=day * 86400,
                             start=str(pd.Timestamp("2024-01-01") + pd.Timedelta(days=(day - 365) + (1 if day - 365 >= 59 else 0)))[5:10],
                             weekday="Mon Tue Wed Thu Fri Sat Sun".split()[day % 7], active_hours_in_validation_week=int(active[c]), eligible_cycles=len(ok)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = plan()
    assert t.groupby("fault").size().eq(N).all() and t.cycle_day.between(21, 24).all()
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))
