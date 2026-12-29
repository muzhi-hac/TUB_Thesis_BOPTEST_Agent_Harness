"""Print or load the counterfactual reference (true links) of every fault event. Scoring only."""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src")]
import mechanism as mc  # noqa: E402


def references(events, pairs):
    lab, out = pd.read_csv(Path(events) / "labels.csv"), {}
    for r in lab[lab.source != "clean"].itertuples():
        d = next(Path(p) / r.source for p in pairs if (Path(p) / r.source / "fault.csv").exists())
        loads, arm = pd.read_csv(d / "loads.csv"), {}
        for a in ("fault", "normal"):
            arm[a] = pd.concat([pd.read_csv(d / f"{a}.csv"), loads.filter(like=a + "_").rename(columns=lambda c: c[len(a) + 1:])], axis=1)
        change = mc.twin_changes(r.building, arm["fault"], arm["normal"], int(r.onset_h) - 1)
        out[r.event] = mc.reference(r.building, r.label, r.trigger_load, change), change
    return lab.set_index("event"), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    lab, ref = references(a.events, a.pairs)
    for e, (r, ch) in ref.items():
        print(f"\n{lab.source[e]} {lab.label[e]} trigger {lab.trigger_load[e]}\n  changed:", {k: v for k, v in ch.items() if v})
        print("  NO REFERENCE" if r is None else f"  {len(r['links'])} true links; " + "; ".join(f"{t}: {len(c)} chains, shortest {[x[0] for x in min(c, key=len)] + [t]}" for t, c in r["chains"].items()))
