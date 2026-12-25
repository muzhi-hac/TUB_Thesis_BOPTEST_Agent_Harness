"""Provisional detector per building from the development comparison (wp1_compare.py).

Every family uses the agreed 24-hour history (scheme D); the other histories are an ablation and are not selectable.
Rule: 1) at least 90 % alarm-free normal days for every load; 2) highest window F1, mean of seeds;
3) every configuration whose F1 difference to the best has a 95 % interval including zero (paired bootstrap of
28-day cycles) counts as tied, and among the ties the preferred order is: exact tree SHAP (LightGBM), MLP, LSTM,
linear.
Usage: python 07_Code/experiments/wp1_select.py [--dir 07_Code/wp1/dev_24h]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["lightgbm", "mlp", "lstm", "linear_qr"]


def f1(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def counts(w):
    """Per configuration, seed and cycle: detected faults, alarmed fault-free dates, missed faults."""
    a = w.assign(alarm=w.first_h.notna(), cycle=w.start_day // 28).groupby(["model", "scheme", "seed", "arm", "case", "start_day", "cycle"]).alarm.any().reset_index()
    a = a[(a.arm == "fault") | ~a.duplicated(["model", "scheme", "seed", "arm", "start_day"])]
    a["tp"], a["fp"], a["fn"] = [(x).astype(int) for x in ((a.arm == "fault") & a.alarm, (a.arm == "normal") & a.alarm, (a.arm == "fault") & ~a.alarm)]
    return a.groupby(["model", "scheme", "seed", "cycle"])[["tp", "fp", "fn"]].sum().unstack("cycle", fill_value=0)


def select(models, windows, n=4000, scheme="D"):
    models, windows = models[models.scheme == scheme], windows[windows.scheme == scheme]
    out = []
    for b, w in windows.groupby("building"):
        c = counts(w)
        cyc = c.columns.get_level_values("cycle").unique()
        cube = np.stack([c[k][cyc].to_numpy() for k in ("tp", "fp", "fn")])                    # stat x run x cycle
        draw = np.random.default_rng(0).integers(len(cyc), size=(n, len(cyc)))
        boot = pd.DataFrame(f1(*cube[:, :, draw].sum(-1)), index=c.index).groupby(["model", "scheme"]).mean()
        point = pd.Series(f1(*cube.sum(-1)), index=c.index).groupby(["model", "scheme"]).mean()
        spec = models[models.building == b].groupby(["model", "scheme", "load"]).day_specificity.mean().groupby(["model", "scheme"]).min()
        ok = point.index[spec.reindex(point.index) >= .90]
        best = point[ok].idxmax()
        d = boot.loc[ok].sub(boot.loc[best])
        t = pd.DataFrame(dict(f1=point[ok], min_day_specificity=spec[ok], diff_low=d.quantile(.025, axis=1), diff_high=d.quantile(.975, axis=1))).reset_index()
        t.insert(0, "building", b)
        t["tied"] = t.diff_high >= 0
        t["rank"] = t.model.map(ORDER.index)
        t["selected"] = t.index == t[t.tied].sort_values(["rank", "f1"], ascending=[True, False]).index[0]
        out.append(t.drop(columns="rank").sort_values("f1", ascending=False))
    return pd.concat(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("07_Code/wp1/dev_24h"))
    a = ap.parse_args()
    t = select(pd.read_csv(a.dir / "models.csv"), pd.read_csv(a.dir / "windows.csv"))
    t.to_csv(a.dir / "selection.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
