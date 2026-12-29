"""WP2 tables: Evidence F1, Mechanism F1, Physical Consistency Score, plus cause accuracy, tokens and time.

A run without a valid report scores 0. F1 values need a fault with a reference chain; other events count only for
the physical score. Repeats of an event are averaged first; intervals as in attribution_score.py.
Usage: python 07_Code/experiments/wp2_score.py --events DIR --pairs DIR [DIR ...] --runs DIR --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
import mechanism as mc  # noqa: E402
from attribution_score import CachedEvent, paired, table  # noqa: E402
from report_check import check  # noqa: E402
from wp2_reference import references  # noqa: E402

F1 = ["ev_precision", "ev_recall", "ev_f1", "mech_precision", "mech_recall", "mech_f1"]


def score(events, pairs, runs, exclude=None):
    base = table(events, runs, exclude).set_index(["event", "condition", "repeat"])
    labels, refs = references(events, pairs)
    rows, cache = [], {}
    for f in sorted(Path(runs).glob("*.json")):
        r = json.loads(f.read_text())
        key = r["event"], r["condition"], r["repeat"]
        if key not in base.index or not key[1].startswith("wp2_"):
            continue
        ev = cache.get(key[0]) or cache.setdefault(key[0], CachedEvent(Path(events) / key[0], r["config"]["point_view"]))
        ref, change = refs.get(key[0], (None, None))
        rep, row = r["report"], dict(zip(("event", "condition", "repeat"), key))
        if ref:
            row.update(dict.fromkeys(F1, 0.0))
        if rep:
            c = check(rep, ev, r["evidence"])
            if ref and not c["schema_errors"]:
                row.update(mc.mechanism_f1(rep, ref), **mc.evidence_f1(rep, c["errors"], ref, ev))
            row["physical"] = mc.physical_score(rep, ev.info["building"], mc.usual_changes(ev), change)
        else:
            row["physical"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows).merge(base.reset_index(), on=["event", "condition", "repeat"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path)
    a = ap.parse_args()
    t = score(a.events, a.pairs, a.runs, a.exclude)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "per_run.csv", index=False, float_format="%.4f")
    cols = F1 + ["physical", "correct", "verified", "failed", "tokens", "wall_s"]
    per_event = t.groupby(["condition", "event"])[cols].mean()
    s = per_event.groupby("condition").mean()
    s.insert(0, "events_with_reference", per_event.ev_f1.groupby("condition").count())
    s.insert(0, "events", per_event.groupby("condition").size())
    s.to_csv(a.out / "summary.csv", float_format="%.4f")
    def both(m, pair):
        """Events that have the metric in both conditions; an empty mechanism on a false alarm has no physical score."""
        u = t[t[m].notna() & t.condition.isin(pair)]
        return u[u.groupby("event").condition.transform("nunique") == 2]
    pairs = [p for p in (("wp2_shap", "wp2_knowledge"), ("wp2_shap", "wp2_control"), ("wp2_knowledge", "wp2_control")) if set(p) <= set(t.condition)]
    d = [paired(both(m, p), *p, m) for p in pairs for m in ("ev_f1", "mech_f1", "physical", "correct", "tokens", "wall_s")]
    pd.DataFrame([x for x in d if x]).to_csv(a.out / "paired.csv", index=False, float_format="%.4f")
    print(s.round(3).T.to_string())
    print(pd.DataFrame([x for x in d if x]).round(3).to_string(index=False))
