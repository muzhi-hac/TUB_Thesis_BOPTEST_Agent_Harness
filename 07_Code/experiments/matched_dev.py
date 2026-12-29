"""Additional WP3 diagnostic set, development only, fixed MLP seed zero.
No external inference. Use exactly d consecutive observations for both classes.
"""
from pathlib import Path
import hashlib
import json
import argparse
import pandas as pd
import numpy as np
import run_wp1_full as w
from agent_tools import ToolBox
from context_builder import check_leaks
from evidence import time_label, hvac_signal_changes


def evidence(tb,load,last,out):
    d=tb.rules[load]['d']
    rr=np.arange(last+1-d,last+1)
    if not tb.labels.iloc[rr].eq('val').all():
        raise ValueError('not a validation event')
    a,b=[time_label(tb.df.sim_time_s.iloc[i]).split(',')[0] for i in [rr[0],rr[-1]]]
    signals=hvac_signal_changes(tb.df,rr,tb.signals,{k:v.get('unit') for k,v in tb.dictionary['columns'].items()})
    tools={'detector':tb.detect_anomalies(load,a,b),'predictions':tb.predict_load(load,a,b),
           'shap':tb.get_shap_evidence(load,a,b),'history':tb.get_model_track_record(load,a,b)}
    if len(tools['detector']['events'])!=1 or tools['detector']['events'][0]['duration_h']!=d:
        raise ValueError('Cannot reproduce confirmation')
    obj={'tools':tools,'hvac_signals':signals,'knowledge':tb.knowledge}
    check_leaks(obj)
    text=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)
    key=hashlib.sha256(text.encode()).hexdigest()[:20]
    (out/(key+'.json')).write_text(text)
    return key


def run(base,out):
    out.mkdir(exist_ok=False,parents=True)
    inputs=out/'inputs'
    inputs.mkdir()
    alerts=pd.read_csv(base/'challenge_v1/alerts.csv')
    rows=[]
    for (building,load),g in alerts[alerts.primary].groupby(['building','load']):
        office=building=='office'
        folder,alias=(w.BUILDINGS[0],'building_1') if office else (w.BUILDINGS[1],'building_2')
        def box(**kwargs):
            return ToolBox(folder,alias,family='mlp',seed=0,snapshot_root=base/'search_v2',**kwargs)
        clean=box()
        clean._model(load)
        meta=dict(building=building,load=load,**clean.rules[load])
        for r in g.itertuples():
            key=evidence(clean,load,r.confirm_row,inputs)
            rows.append(dict(**meta,label='dismiss',source='fp'+str(r.cluster),key=key,eligible=True))
        for path in sorted((base/'paired_dev').glob('O*' if office else 'R*')):
            if path.name=='O4':
                continue  # cooling intervention; no matching clean cooling alarms in primary setup
            arm=box(pair_dir=path,arm='fault')
            _,y,P,_,_=arm._model(load)
            ix=arm.pair_rows[:72]
            def first(values):
                z=w.zscore(values,*P[ix].T,w.W_MIN)
                ev=w.detect_events(z,**arm.rules[load])
                return ev[0][0]+meta['d'] if ev else None
            fault=first(y[ix])
            normal=first(np.maximum(0,arm.paired['normal_'+load].to_numpy()[:72]))
            eligible=fault is not None and normal is None
            key=evidence(arm,load,int(ix[fault-1]),inputs) if eligible else ''
            rows.append(dict(**meta,label='retain',source=path.name,key=key,
                             intervention_h=fault,twin_h=normal,eligible=eligible))
    candidates=pd.DataFrame(rows)
    candidates.to_csv(out/'private_candidates.csv',index=False)
    print(candidates.to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    run(w.DATA,args.dest)
