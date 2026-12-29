"""Read only trusted, locally produced bundles; validate the saved dev run without refitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_wp1_full as w
from wp1_bundle import load_bundle


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def validate_grid(folder, family, chosen, best_loss):
    configs=w.configs_for(family)
    files=sorted(folder.glob('cfg*.json'))
    ensure(len(configs)==len(files)==8, 'Expected eight configuration records')
    losses=[]
    for i,fn in enumerate(files):
        cfg=json.loads(fn.read_text())
        ensure((cfg['id'],cfg['config'])==(i,configs[i]), 'Search configuration drift')
        ensure(np.isfinite(cfg['loss']), 'Invalid search loss')
        losses.append(cfg['loss'])
    ensure(chosen==configs[int(np.argmin(losses))], 'Not the inner winner')
    np.testing.assert_allclose(min(losses),best_loss,rtol=1e-7,atol=1e-8)


def verify(root):
    root=root.resolve()
    dev=pd.read_csv(root/'dev.csv')
    keys=['building','load','model','seed']
    ensure(len(dev)==60 and not dev.duplicated(keys).any() and dev.bundle.nunique()==60,'Design incomplete')
    stats=[]
    for folder in w.BUILDINGS:
        building=folder.split('_')[0]
        df,labels,X,day,hour=w.load_building(folder)
        tr,va=[(labels==s).to_numpy() for s in ('train','val')]
        ensure(va.sum()==1872 and tr.sum()==3744, 'Unexpected split')
        starts=np.flatnonzero(va & (hour==0))
        block=day[va]//28
        for load in w.available_loads(df.loc[tr]):
            y=np.maximum(0,df[load].to_numpy())
            naive=w.SeasonalNaive().fit(y,np.flatnonzero(tr)).predict_rows(np.flatnonzero(va))
            for family in w.MODELS:
                group=dev[(dev.building==building)&(dev.load==load)&(dev.model==family)]
                ensure(set(group.seed)=={0,1,2} and group.config.nunique()==1, 'Seed/config mismatch')
                folder_id=f'{building}_{load}_{family}'
                validate_grid(root/folder_id,family,json.loads(group.iloc[0].config),group.iloc[0].best_inner)
                for r in group.itertuples():
                    path=(root/r.bundle).resolve()
                    ensure(path.is_relative_to(root/folder_id), 'Bundle outside expected directory')
                    ensure(path.parts[-4:]==(building,load,family,str(r.seed)), 'Bundle identity mismatch')
                    m,meta=load_bundle(path,X.columns)
                    ensure(meta['family']==family and meta['seed']==r.seed and meta['config']==json.loads(r.config),
                           'Different model configuration')
                    ensure(meta['kdg']==[r.k,r.d,r.g] and meta['width_floor']==w.W_MIN, 'Detector drift')
                    raw=w._predict(m,family,X[va],X)
                    rows,fc=w.forecast_days(m,family,df,starts,r.seed)
                    np.testing.assert_array_equal(rows,np.flatnonzero(va))
                    P,pc=w.calibration.grouped(y[va],raw,w.ACTIVE_KW,block)
                    F,pf=w.calibration.grouped(y[va],fc,w.ACTIVE_KW,block)
                    for reported,saved,rebuilt in [(r.calibration_realized,meta['realized'],pc),
                                                   (r.calibration_forecast,meta['forecast'],pf)]:
                        ensure(json.loads(reported)==saved,'Saved calibrator mismatch')
                        for kind in ('active','inactive'):
                            for field in ('q_lo','q_hi','n_val'):
                                np.testing.assert_allclose(saved[kind][field],rebuilt[kind][field],rtol=1e-5,atol=1e-6)
                    checks={}
                    for prefix,pred in [('raw',raw),('det',P),('forecast',F),('naive',naive)]:
                        values=w.evaluate(y[va],*pred.T,active_threshold=w.ACTIVE_KW)
                        checks.update({prefix+'_'+k:v for k,v in values.items()})
                    checks['skill']=1-checks['forecast_pinball_mean']/checks['naive_pinball_mean']
                    z=w.zscore(y[va],*P.T,w.W_MIN)
                    checks['clean_fa_day']=len(w.detect_events(z,*meta['kdg'],block_id=block))/78
                    for name,value in checks.items():
                        np.testing.assert_allclose(value,getattr(r,name),equal_nan=True,atol=1e-6,rtol=1e-5,
                                                   err_msg=f'{folder_id}:{r.seed}:{name}')
                    stats.append(dict(building=building,load=load,model=family,seed=r.seed,
                                      weights_sha256=meta['sha256'],metrics_checked=len(checks),
                                      skill=checks['skill'],clean_fa_day=checks['clean_fa_day']))
                print(folder_id,'3 seeds OK',flush=True)
    ensure(len(stats)==60,'Unexpected task count')
    return pd.DataFrame(stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('audit',type=Path)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(4)
    result=verify(args.root)
    result.to_csv(args.audit,index=False,mode='x')
    print(len(result),'models;',result.metrics_checked.sum(),'metric cells')
