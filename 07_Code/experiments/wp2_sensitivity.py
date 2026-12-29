"""How much do the WP2 scores depend on the author's graph? Adds one physical link that was found missing AFTER scoring.

supply_airflow -> zone_temperature (sign depends on whether the supply air is colder or warmer than the room). The main
results keep the original graph; this table only shows the effect of the gap.
Usage: python 07_Code/experiments/wp2_sensitivity.py --events DIR --pairs DIR [DIR ...] --runs DIR --out FILE.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
import mechanism as mc  # noqa: E402
from wp2_score import score  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for name in ("original", "with airflow -> room"):
        if name != "original":
            mc.GRAPH["building_1"][("supply_airflow", "zone_temperature")] = 0
        t = score(a.events, a.pairs, a.runs)
        rows.append(t.groupby(["condition", "event"])[["ev_f1", "mech_f1", "physical"]].mean().groupby("condition").mean().assign(graph=name))
    r = pd.concat(rows).reset_index()
    r.to_csv(a.out, index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))
