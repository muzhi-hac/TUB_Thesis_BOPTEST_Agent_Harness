"""Train-only search followed by out-of-block validation. Never score test data."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
import run_wp1_full as w
from wp1_dev import audit


def train(job):
    folder, load, family, root, pilot = job
    b = folder.split('_')[0]
    path = root / f'{b}_{load}_{family}'
    path.mkdir(exist_ok=True)
    df, labels, X, day, _ = w.load_building(folder)
    tr = (labels == 'train').to_numpy()
    inner = tr & np.isin(day % 28, w.INNER_VAL_DAYS)
    fit = tr & ~inner
    y = np.maximum(df[load].to_numpy(), 0.)
    for i, cfg in enumerate(w.configs_for(family)):
        file = path / f'cfg{i}.json'
        if file.exists():
            if json.loads(file.read_text())['config'] != cfg:
                raise ValueError('Configuration changed; start a new directory')
            continue
        m = w.MODELS[family](seed=0, **cfg)
        start = time.perf_counter()
        w._fit(m, family, X[fit], y[fit], day[fit]%28 == 10, X)
        score = w.evaluate(y[inner], *w._predict(m, family, X[inner], X).T, w.ACTIVE_KW)['pinball_mean']
        if not np.isfinite(score):
            raise ValueError('invalid validation loss')
        file.with_suffix('.tmp').write_text(json.dumps(dict(id=i, config=cfg, loss=score, seconds=time.perf_counter()-start)))
        file.with_suffix('.tmp').replace(file)
    best = min((json.loads(f.read_text()) for f in sorted(path.glob('cfg*.json'))), key=lambda r:r['loss'])
    for seed in range(3):
        out = path / f'seed{seed}.csv'
        if out.exists():
            continue
        import tempfile
        snapshots = tempfile.mkdtemp(dir=path)
        start = time.perf_counter()
        row = audit((folder, load, family, seed, best['config'], pilot, snapshots))
        row.update(bundle=str(Path(snapshots).resolve().relative_to(root.resolve())/b/load/family/str(seed)),
                   audit_s=time.perf_counter()-start, best_inner=best['loss'])
        pd.DataFrame([row]).to_csv(out.with_suffix('.tmp'), index=False)
        out.with_suffix('.tmp').replace(out)
    return path.name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--pilot', required=True)
    args = ap.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    tasks=[]
    for folder in w.BUILDINGS:
        df, labels, *_ = w.load_building(folder)
        for load in w.available_loads(df.loc[labels=='train']):
            for family in ['lstm','mlp','linear_qr','lightgbm']:
                tasks.append((folder, load, family, args.root, args.pilot))
    with ProcessPoolExecutor(2, mp_context=get_context('spawn'), max_tasks_per_child=1) as pool:
        for f in as_completed([pool.submit(train,t) for t in tasks]):
            print('Completed',f.result(),flush=True)
    rows = pd.concat([pd.read_csv(p) for p in sorted(args.root.glob('*/seed*.csv'))])
    from summarize_wp1_dev import summarize
    table, r3 = summarize(rows)
    rows.to_csv(args.root/'dev.csv', index=False)
    table.to_csv(args.root/'summary.csv')
    r3.to_csv(args.root/'r3.csv', index=False)
    print(table.to_string())
