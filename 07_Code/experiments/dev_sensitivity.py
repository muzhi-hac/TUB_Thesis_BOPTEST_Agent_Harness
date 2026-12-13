"""Fixed-origin stress check: no test or validation targets, no future-tuned configs."""
import sys
import time
import platform
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import run_wp1_full as w


def evaluate(task):
    folder, load, family = task
    df, labels, X, day, hour = w.load_building(folder)
    y=np.maximum(0,df[load].to_numpy())
    tr=(labels=='train').to_numpy()
    train=tr & (day//28<9)
    future=tr & (day//28>=9) & (day%28>=6) & (day%28<=10)
    assert day[train].max()<day[future].min()
    wd=(365+day)%7
    m=w.MODELS[family](seed=0)
    start=time.perf_counter()
    w._fit(m,family,X[train],y[train],np.isin(day[train]%28,[11,12]),X)
    fit_s=time.perf_counter()-start
    rows,P=w.forecast_days(m,family,df,np.where(future & (hour==0))[0],0)
    assert np.array_equal(rows,np.flatnonzero(future))
    naive=w.SeasonalNaive().fit(y,np.flatnonzero(train)).predict_rows(rows)
    out=[]
    for group,mask in [('all',wd[rows]<5),('Mon',wd[rows]==0),('Tue-Fri',wd[rows]>0)]:
        assert mask.sum() == {'all':480,'Mon':96,'Tue-Fri':384}[group]
        metric=lambda p:w.evaluate(y[rows[mask]],*p[mask].T,w.ACTIVE_KW)
        model,ref=metric(P),metric(naive)
        out.append(dict(building=folder.split('_')[0],load=load,model=family,group=group,n=int(mask.sum()),
                        pinball=model['pinball_mean'],naive=ref['pinball_mean'],mae=model['MAE'],
                        fit_s=fit_s,peak_process_mb=w._rss_mb(),machine=platform.machine()))
    return out


if __name__=='__main__':
    jobs=[]
    for folder in w.BUILDINGS:
        df,labels,*_=w.load_building(folder)
        for load in w.available_loads(df.loc[labels=='train']):
            jobs.extend((folder,load,f) for f in w.MODELS)
    with ProcessPoolExecutor(1,mp_context=get_context('spawn'),max_tasks_per_child=1) as pool:
        for i,batch in enumerate(pool.map(evaluate,jobs)):
            pd.DataFrame(batch).to_csv(sys.argv[1],mode='x' if not i else 'a',header=not i,index=False)
            print(i+1,jobs[i],flush=True)
