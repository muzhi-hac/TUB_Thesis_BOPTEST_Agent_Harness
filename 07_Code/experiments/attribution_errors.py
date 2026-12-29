"""Why were answers wrong? For every wrong run: was each group of key evidence queried at all?

Also reports, for all T1 runs, how often the building description was read and how accuracy depends on it.
Development analysis only. Usage: python attribution_errors.py --events DIR --runs DIR [--conditions T0 T1]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from attribution_score import KEY_EVIDENCE


def load(events, runs, conditions):
    labels = pd.read_csv(events / "labels.csv").set_index("event")
    rows = []
    for f in sorted(runs.glob("*.json")):
        r = json.loads(f.read_text())
        if r["event"] not in labels.index or r["condition"] not in conditions:
            continue
        lab = labels.loc[r["event"]]
        groups = KEY_EVIDENCE.get(lab.label, [])
        seen = [any(re.search(g, p) for p in r["points"]) for g in groups]
        steps = [e["request"] for e in r["log"] if e["type"] == "tool"]
        rep = r["report"] or {}
        rows.append(dict(event=r["event"], source=lab.source, condition=r["condition"], repeat=r["repeat"], label=lab.label, cause=rep.get("primary_cause"),
                         correct=rep.get("primary_cause") == lab.label, key_points_queried=all(seen) if groups else None,
                         read_description="building_knowledge" in steps, queries=len(steps), points=len(r["points"]), reasoning=rep.get("reasoning", "")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", default=["T0", "T1"])
    a = ap.parse_args()
    t = load(a.events, a.runs, a.conditions)
    print(t.assign(key_points_queried=t.key_points_queried.astype("string")).groupby(["condition", "key_points_queried"], dropna=False).correct.agg(["size", "mean"]).round(2).to_string())
    print(t.groupby(["condition", "read_description"]).correct.agg(["size", "mean"]).round(2).to_string())
    for _, r in t[~t.correct].iterrows():
        print(f"\n[{r.source} {r.event} {r.condition} #{r["repeat"]}] {r.label} -> {r.cause}; key points queried: {r.key_points_queried}; queries {r.queries}\n  {r.reasoning[:420]}")
