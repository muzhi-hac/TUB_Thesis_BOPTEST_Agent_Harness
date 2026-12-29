"""WP1 cost metric: SHAP computation time per model family.

For each family (default configuration, seed 0) and each building's heating load,
explain the P50 prediction for one 24 h window (24 rows) with
  - the family's natural explainer: LinearSHAP (linear), TreeSHAP (LightGBM),
    DeepSHAP (MLP), GradientSHAP (LSTM: DeepSHAP does not support LSTM layers);
  - KernelSHAP (model-agnostic reference) for the tabular models, 500 samples,
    50-row k-means background. Not run for the LSTM (its input is a 24 x features window).
Run alone (no other heavy jobs) for comparable timings.

Run from the repo root:  python 07_Code/experiments/run_shap_timing.py
"""
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
from features import build_features  # noqa: E402
from models import MODELS  # noqa: E402
from splits import make_split_labels  # noqa: E402

warnings.filterwarnings("ignore")
OUT = REPO / "07_Code" / "experiments" / "results"
CASES = [("office_multizone_office_simple_air", "heating_kw"), ("residential_bestest_hydronic_heat_pump", "heating_kw")]
N_ROWS, BG, NSAMPLES = 24, 50, 500


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    import shap
    import torch
    torch.set_num_threads(4)
    rows = []
    for folder, load in CASES:
        df = pd.read_csv(REPO / "06_Data" / folder / "timeseries.csv")
        labels = make_split_labels(df["sim_time_s"])
        X = build_features(df)
        y = np.clip(df[load].to_numpy(), 0, None)
        tr, te = (labels == "train").to_numpy(), (labels == "test").to_numpy()
        target = X[te].iloc[24 * 10: 24 * 10 + N_ROWS]                    # one test day
        bg_rows = X[tr].sample(BG, random_state=0)
        for fam in MODELS:
            m = MODELS[fam](seed=0)
            kw = {"X_context": X} if fam == "lstm" else {}
            m.fit(X[tr], y[tr], **kw)
            natural = None
            if fam == "lightgbm":
                b = m.models[1].booster_
                _, natural = timed(lambda: b.predict(target, pred_contrib=True))
                name = "TreeSHAP"
            elif fam == "linear_qr":
                Zb, Zt = m.pre.transform(bg_rows), m.pre.transform(target)
                _, natural = timed(lambda: shap.LinearExplainer(m.models[1], Zb).shap_values(Zt))
                name = "LinearSHAP"
            elif fam == "mlp":
                Zb = torch.tensor(m.pre.transform(bg_rows).astype(np.float32))
                Zt = torch.tensor(m.pre.transform(target).astype(np.float32))
                _, natural = timed(lambda: shap.DeepExplainer(m.net, Zb).shap_values(Zt))
                name = "DeepSHAP"
            else:
                Wb = torch.tensor(m._windows(bg_rows, X))
                Wt = torch.tensor(m._windows(target, X))
                _, natural = timed(lambda: shap.GradientExplainer(m.net, Wb).shap_values(Wt))
                name = "GradientSHAP"
            rows.append({"building": folder.split("_")[0], "model": fam, "explainer": name,
                         "seconds_per_24h": natural, "ms_per_row": 1000 * natural / N_ROWS})
            if fam != "lstm":
                f = lambda A: m.predict(pd.DataFrame(A, columns=X.columns))[:, 1]
                bg = shap.kmeans(X[tr].to_numpy(), BG)
                _, k = timed(lambda: shap.KernelExplainer(f, bg).shap_values(target.to_numpy(), nsamples=NSAMPLES, silent=True))
                rows.append({"building": folder.split("_")[0], "model": fam, "explainer": "KernelSHAP",
                             "seconds_per_24h": k, "ms_per_row": 1000 * k / N_ROWS})
            print(rows[-2:] if fam != "lstm" else rows[-1:], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"shap_timing_{date.today().isoformat()}.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
