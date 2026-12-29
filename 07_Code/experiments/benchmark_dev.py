"""Serial same-machine cost check for selected configurations on normal validation days."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import sys
import time
import platform
import numpy as np
import pandas as pd
import run_wp1_full as w
from agent_tools import shap_contributions


def trial(r):
    import shap
    import torch
    torch.set_num_threads(4)
    folder=next(x for x in w.BUILDINGS if x.startswith(r['building']+'_'))
    df, labels, X, day, h = w.load_building(folder)
    tr=(labels=='train').to_numpy()
    va=(labels=='val').to_numpy()
    y=np.maximum(0,df[r['load']].to_numpy())
    family=r['model']
    m=w.MODELS[family](seed=0,**json.loads(r['config']))
    t0=time.perf_counter()
    w._fit(m,family,X[tr],y[tr],np.isin(day[tr]%28,w.INNER_VAL_DAYS),X)
    fit_s=time.perf_counter()-t0
    target=X[va].iloc[:24]
    bg=X[tr]
    def clock(fn):
        fn()
        samples=[]
        for _ in range(3):
            start=time.perf_counter()
            val=fn()
            samples.append(time.perf_counter()-start)
            assert np.isfinite(np.asarray(val)).all()
        return float(np.median(samples))
    infer=clock(lambda:w._predict(m,family,target,X))
    attr=clock(lambda:shap_contributions(m,family,target,bg,X))
    return dict(model=family,building=r['building'],load=r['load'],fit_s=fit_s,infer_ms_24=1000*infer,
                shap_s_24=attr,peak_process_mb=w._rss_mb(),seed=0,machine=platform.machine(),
                shap_version=shap.__version__,torch_version=str(torch.__version__))


if __name__=='__main__':
    root=Path(sys.argv[1])
    out=root/'cost_dev.csv'
    jobs=pd.read_csv(root/'dev.csv').query("seed == 0").to_dict("records")
    existing=set()
    if out.exists():
        existing={(r.building,r.load,r.model) for r in pd.read_csv(out).itertuples()}
    with ProcessPoolExecutor(1,mp_context=get_context('spawn'),max_tasks_per_child=1) as pool:
        for job in jobs:
            if (job['building'],job['load'],job['model']) in existing:
                continue
            row=pool.submit(trial,job).result()
            pd.DataFrame([row]).to_csv(out,index=False,mode='a',header=not out.exists())
            print(row,flush=True)
