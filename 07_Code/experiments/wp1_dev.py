"""Validation-only audit. Reuse prior inner-search hyperparameters, not prior predictions."""
import argparse
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
import run_wp1_full as w


def audit(args):
    folder, load, family, seed, cfg, pilot, snapshots = args
    df, labels, X, day, hour = w.load_building(folder)
    b = folder.split("_")[0]
    tr, va = [(labels == split).to_numpy() for split in ("train", "val")]
    y = np.clip(df[load].to_numpy(), 0, None)
    m = w.MODELS[family](seed=seed, **cfg)
    w._fit(m, family, X[tr], y[tr], np.isin(day[tr] % 28, w.INNER_VAL_DAYS), X)
    block = day[va] // 28
    raw = w._predict(m, family, X[va], X)
    P, cp = w.calibration.grouped(y[va], raw, w.ACTIVE_KW, block)
    starts = np.where(va & (hour == 0))[0]
    rows, fc = w.forecast_days(m, family, df, starts, seed)
    assert np.array_equal(rows, np.flatnonzero(va))
    F, cf = w.calibration.grouped(y[va], fc, w.ACTIVE_KW, block)
    naive = w.SeasonalNaive().fit(y, np.flatnonzero(tr)).predict_rows(rows)
    metric = lambda pred: w.evaluate(y[va], *pred.T, active_threshold=w.ACTIVE_KW)
    out = dict(building=b, load=load, model=family, seed=seed, config=json.dumps(cfg),
               calibration_realized=json.dumps(cp), calibration_forecast=json.dumps(cf))
    for label, pred in [('raw', raw), ('det', P), ('forecast', F), ('naive', naive)]:
        out.update({label+'_'+k: v for k, v in metric(pred).items()})
    out['skill'] = 1 - out['forecast_pinball_mean'] / out['naive_pinball_mean']
    active = y[tr & (y > w.ACTIVE_KW)]
    yf = w.sf.inject(y[va], hour[va], b, load, day[va],
                     np.quantile(active, .95) if len(active) else 0, y[tr].max())
    truth = [r for _, mask in w.sf.fault_windows(b, load, day[va])['val'] for r in w.runs(mask, block)]
    z = lambda obs: w.zscore(obs, *P.T, w.W_MIN)
    clean, faulty, days = z(y[va]), z(yf), va.sum() / 24
    kdg = w.tune_kdg(faulty, block, truth, days, clean) if truth else w.DEFAULT_KDG
    out.update(k=kdg[0], d=kdg[1], g=kdg[2], n_faults=len(truth),
               clean_fa_day=len(w.detect_events(clean, *kdg, block_id=block))/days,
               **w.detection_scores(faulty, block, truth, days, *kdg))
    out.update(r3_normal="", r3_fault="", r3_first_h=np.nan)
    if pilot and b == 'residential' and load == 'heating_kw':
        for name in ('normal','fault'):
            twin = pd.read_csv(Path(pilot)/(name+'.csv'))
            idx = pd.Index(df.sim_time_s[va]).get_indexer(twin.time)
            assert len(idx) == 96 and idx.min() >= 0 and np.all(np.diff(idx) == 1)
            zz = w.zscore(twin.reaQHeaPumCon_y.to_numpy()/1000, *P[idx].T, w.W_MIN)
            alarms = w.detect_events(zz, *kdg)
            out['r3_'+name] = json.dumps(alarms)
            if name == 'fault':
                out['r3_first_h'] = next((s+kdg[1] for s,e in alarms if s+kdg[1] <= 72), np.nan)
    if snapshots:
        from wp1_bundle import save_bundle, load_bundle
        dest = Path(snapshots) / b / load / family / str(seed)
        save_bundle(dest, m, X.columns, cfg, cp, cf, kdg, w.W_MIN)
        restored, _ = load_bundle(dest, X.columns)
        np.testing.assert_allclose(w._predict(restored, family, X[va], X), raw, atol=1e-6)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot')
    parser.add_argument('--snapshots', help='New private directory for development model bundles')
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 3:
        parser.error('Expected one to three seeds')
    cost = pd.read_csv(w.OUT/'wp1full_2026-12-11_cost.csv')
    tasks = [(next(f for f in w.BUILDINGS if f.startswith(r.building+'_')), r.load, r.model,
              r.seed, json.loads(r.best_config), args.pilot, args.snapshots)
             for r in cost.itertuples() if r.seed < args.seeds]
    with open(args.out,'x') as file, ProcessPoolExecutor(3, mp_context=get_context('spawn')) as pool:
        for i, result in enumerate(pool.map(audit, tasks)):
            pd.DataFrame([result]).to_csv(file, index=False, header=i==0)
            file.flush()
            print(i+1, result['building'], result['load'], result['model'], flush=True)
