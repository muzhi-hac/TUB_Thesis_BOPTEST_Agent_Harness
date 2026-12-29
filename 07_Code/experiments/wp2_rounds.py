"""Did the same prompts give the same quality at another time? Round 2 minus round 1 per condition (development runs).

Round 1: wp2_shap and wp2_knowledge together, wp2_control about an hour later. Round 2: all three interleaved.
Usage: python 07_Code/experiments/wp2_rounds.py --dir 07_Code/wp2/metrics_dev
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attribution_score import paired  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    t = pd.concat([pd.read_csv(a.dir / f"{p}{v}" / "per_run.csv").assign(view=v, round=r)
                   for v in ("full", "no_positions") for p, r in (("", "round1"), ("mixed_", "round2"))])
    groups = {**{f"{v}, {c}": g for (v, c), g in t.groupby(["view", "condition"])},
              "both views, wp2_shap + wp2_knowledge": t[t.condition != "wp2_control"], "both views, wp2_control": t[t.condition == "wp2_control"]}
    rows = [dict(group=k, round1=g[g["round"] == "round1"].groupby("event")[m].mean().mean(), round2=g[g["round"] == "round2"].groupby("event")[m].mean().mean(),
                 **paired(g[g[m].notna()].assign(condition=lambda d: d["round"]), "round1", "round2", m)) for k, g in groups.items() for m in ("correct", "ev_f1", "mech_f1")]
    r = pd.DataFrame(rows).drop(columns="comparison")
    r.to_csv(a.dir / "rounds.csv", index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))
