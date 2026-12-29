"""D5: rebuild all WP2/WP3 result tables from run logs, frozen events and private labels.

Evidence values are recomputed from the event data; nothing the model says about itself is used.
Repeats of one event are averaged first. Intervals: paired bootstrap over building x 28-day
cycle, resampled within each building. With few blocks they are descriptive only.

Usage: python 07_Code/experiments/attribution_score.py --events DIR --runs DIR --out DIR
"""
import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causes import NONE, UNSURE  # noqa: E402
from report_check import check  # noqa: E402
from telemetry import Event  # noqa: E402

# "Right label for the wrong reason" check: one correct citation from EVERY group is needed.
# Fixed from the physics of each cause before the development batch was scored (2026-12-25).
# Groups list signal and measured effect as alternatives, so both point views can satisfy them.
_ROOM1, _ROOM2 = r"TZon_y$", r"^(reaTZon_y)$"
KEY_EVIDENCE = {
    "reheat_valve_stuck_open": [r"yReaHea_u$|reaZon\w+_TSup_y$", _ROOM1],
    "outdoor_air_damper_stuck_open": [r"yOA_u$|TMix_y$", r"^outdoor_temperature_c$|TRet_y$"],
    "night_setback_not_active": [r"TZonHeaSet_u$"],
    "supply_air_setpoint_too_high": [r"TSupSet_u$"],
    "cooling_valve_stuck": [r"yCoo_u$|Ahu_TSup_y$", r"TSupSet_u$|^cooling_kw$|TMix_y$|yCoo_u$"],
    "duct_pressure_setpoint_too_high": [r"dpSet_u$|dp_sup_y$"],
    "room_setpoint_too_high": [r"^(oveTSet_u|reaTSetHea_y)$"],
    "setback_not_active": [r"^(oveTSet_u|reaTSetHea_y)$"],
    "heat_pump_stuck_at_high_output": [r"^(oveHeaPumY_u|reaPHeaPum_y|reaQHeaPumCon_y)$", _ROOM2],
    "heat_pump_not_running": [r"^(oveHeaPumY_u|reaPHeaPum_y|reaQHeaPumCon_y)$", _ROOM2],
    "evaporator_fan_always_on": [r"^(oveFan_u|reaPFan_y)$", r"^(oveHeaPumY_u|reaPHeaPum_y|reaQHeaPumCon_y)$"],
}
PAIRS = [("T0", "T1"), ("shap_only", "shap_knowledge")]


class CachedEvent(Event):
    """Same data and computations; the hour labels are built once instead of for every value."""

    def label(self, i):
        if not hasattr(self, "_labels"):
            self._labels = [Event.label(self, k) for k in range(len(self.data))]
        return self._labels[i]


def drivers(report, shap):
    """Share of the named top-3 drivers that are in the SHAP top 3 with the right direction."""
    named = (report or {}).get("main_drivers")
    if named is None:
        return np.nan
    top = {(s["driver"], s["direction"]) for s in shap[:3]}
    return len({(d["driver"], d["direction"]) for d in named} & top) / 3


def key_evidence(report, result, label):
    """True/False for equipment causes, NaN for false alarms (no single defining symptom)."""
    if label not in KEY_EVIDENCE:
        return np.nan
    if not report or result["schema_errors"] or report["primary_cause"] != label:
        return False
    cited = [o["point"] for o, bad in zip(report["observations"], result["errors"]) if not bad]
    return all(any(re.search(g, p) for p in cited) for g in KEY_EVIDENCE[label])


def table(events, runs, exclude=None):
    """Runs of the events in `events`; `exclude` drops the events of another set (e.g. those used for tuning)."""
    labels = pd.read_csv(events / "labels.csv").set_index("event")
    if exclude:
        labels = labels.drop(pd.read_csv(exclude / "labels.csv").event, errors="ignore")
    cache, rows = {}, []
    for f in sorted(runs.glob("*.json")):
        r = json.loads(f.read_text())
        if r["event"] not in labels.index or r["failure"] == "provider_error":    # technical, not an answer: counts as missing
            continue
        ev = cache.get(r["event"]) or cache.setdefault(r["event"], CachedEvent(events / r["event"], r["config"]["point_view"]))
        lab, rep = labels.loc[r["event"]], r["report"]
        c = check(rep, ev, r["evidence"]) if rep else {}
        cause = rep.get("primary_cause") if rep and not c["schema_errors"] else None
        rows.append(dict(event=r["event"], building=lab.building, block=lab.block, source=lab.source, label=lab.label,
                         condition=r["condition"], repeat=r["repeat"], failure=r["failure"], cause=cause,
                         failed=cause is None, verified=bool(c.get("verified")), covered=cause not in (None, UNSURE),
                         correct=cause == lab.label, correct_with_key_evidence=key_evidence(rep, c, lab.label),
                         observations=c.get("n_observations", 0),
                         uncited_numbers=c.get("uncited_numbers_in_text", np.nan), shap_agreement=drivers(rep, ev.shap),
                         points=len(r["points"]), tool_calls=r["tool_calls"], tokens=sum(r["tokens"].values()), reported_tokens=sum(v or 0 for v in r["reported_tokens"].values()) or np.nan, wall_s=r["wall_s"]))
    t = pd.DataFrame(rows)
    expected = {(e, c, k) for c, g in t.groupby("condition") for e in labels.index for k in range(g.repeat.max() + 1)}
    missing = expected - set(zip(t.event, t.condition, t.repeat))
    if missing:
        raise SystemExit(f"{len(missing)} runs missing, e.g. {sorted(missing)[:3]}; finish the batch first")
    return t


def macro_f1(g):
    scores = []
    for c in sorted(set(g.label)):
        tp, fp, fn = ((g.cause == c) & (g.label == c)).sum(), ((g.cause == c) & (g.label != c)).sum(), ((g.cause != c) & (g.label == c)).sum()
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def summary(t):
    out = []
    for cond, g in t.groupby("condition"):
        e = g.groupby("event")[["verified", "failed", "covered", "correct"]].mean()
        real = g.label != NONE
        by_rep = g.groupby("repeat")
        stab = g.groupby("event").cause.agg(lambda s: s.value_counts(dropna=False).iloc[0] / len(s))
        out.append(dict(condition=cond, events=len(e), repeats=g.repeat.nunique(), verified_rate=e.verified.mean(),
                        failure_rate=e.failed.mean(), coverage=e.covered.mean(), top1=e.correct.mean(),
                        top1_equipment=g[real].groupby("event").correct.mean().mean(),
                        key_evidence_equipment=g[real].groupby("event").correct_with_key_evidence.apply(lambda x: x.astype(float).mean()).mean(),
                        top1_false_alarm=g[~real].groupby("event").correct.mean().mean(),
                        macro_f1=by_rep.apply(macro_f1, include_groups=False).mean(),
                        cause_stability=stab.mean() if g.repeat.nunique() > 1 else np.nan,
                        shap_agreement=g.shap_agreement.mean(), points_median=g.points.median(), calls_median=g.tool_calls.median(),
                        tokens_median=g.tokens.median(), tokens_p95=g.tokens.quantile(.95), wall_median=g.wall_s.median(), wall_p95=g.wall_s.quantile(.95)))
    return pd.DataFrame(out)


def paired(t, a, b, metric, n=5000):
    g = t.groupby(["building", "block", "event", "condition"])[metric].mean().unstack()
    if not {a, b} <= set(g.columns):
        return None
    d = (g[b] - g[a]).rename("d").reset_index()
    rng, blocks = np.random.default_rng(0), {k: [x.d.to_numpy() for _, x in v.groupby("block")] for k, v in d.groupby("building")}
    boot = []
    for _ in range(n):
        boot.append(np.concatenate([bl[i] for bl in blocks.values() for i in rng.integers(len(bl), size=len(bl))]).mean())
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(comparison=f"{b} - {a}", metric=metric, events=len(d), blocks=sum(map(len, blocks.values())), difference=d.d.mean(), ci_low=lo, ci_high=hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("events", "runs", "out"):
        ap.add_argument("--" + x, type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="event set whose events are left out")
    a = ap.parse_args()
    t = table(a.events, a.runs, a.exclude)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "per_run.csv", index=False)
    s = summary(t)
    s.to_csv(a.out / "summary.csv", index=False, float_format="%.4f")
    diff = [paired(t, *p, m) for p in PAIRS for m in ("verified", "covered", "correct", "tokens", "wall_s")]
    if any(diff):
        pd.DataFrame([x for x in diff if x]).to_csv(a.out / "paired.csv", index=False, float_format="%.4f")
    print(s.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
