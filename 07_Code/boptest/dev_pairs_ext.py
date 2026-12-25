"""More development pairs: a second date for each intervention and trials of three new ones.

Validation cycles only (no test weeks). Protocol, checks and file format are those of
dev_pairs.py: 7 days warm-up, 72 h intervention, 24 h recovery, each with a fault-free twin.
Names: intervention id + date letter. Interventions share dates only across different ids.

Usage: python 07_Code/boptest/dev_pairs_ext.py --out DIR [--ids R1b O5a ...]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import dev_pairs as dp

old = {k: v[1:] for k, v in dp.PLAN.items()}
PLAN = {
    "R1b": (12, *old["R1"]), "R2b": (2, *old["R2"]), "R3b": (0, *old["R3"]), "R4b": (3, *old["R4"]),
    "R5a": (3, ["oveFan"], "fixed", 1.0), "R5b": (10, ["oveFan"], "fixed", 1.0),              # evaporator fan always on
    "O1b": (12, *old["O1"]), "O2b": (2, *old["O2"]), "O3b": (2, *old["O3"]), "O4b": (5, *old["O4"]),
    "O5a": (6, ["hvac_oveAhu_yCoo"], "fixed", 0.5), "O5b": (7, ["hvac_oveAhu_yCoo"], "fixed", 0.5),   # valve stuck half open
    "O6a": (5, ["hvac_oveAhu_dpSet"], "fixed", 250.0), "O6b": (8, ["hvac_oveAhu_dpSet"], "fixed", 250.0),  # usual 50-83 Pa
}


def one(fid):
    with requests.Session() as s:
        s.trust_env = False
        try:
            dp.pilot(s, fid, dp.payload(s.get(dp.URL + "/version", timeout=10)))
            return fid, "ok"
        except Exception as e:                    # keep the other pairs running, report at the end
            return fid, repr(e)[:300]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", default=list(PLAN), choices=list(PLAN))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    dp.PLAN, dp.OUT = PLAN, a.out.resolve()
    with ThreadPoolExecutor(a.workers) as pool:
        for fid, state in pool.map(one, a.ids):
            print(fid, state, flush=True)
