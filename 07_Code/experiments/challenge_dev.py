"""Collect all natural validation false alarms; keep stress examples separate."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_wp1_full as w
from agent_tools import ToolBox
from evidence import time_label,hvac_signal_changes
from context_builder import check_leaks

def groups(records):
    """Treat overlapping underlying observation windows within a building as one cluster."""
    ordered=sorted(records,key=lambda r:(r['building'],r['start_row'],r['confirm_row']))
    previous=None
    last=-1
    group=0
    for r in ordered:
        if previous!=r['building'] or r['start_row']>last:
            group+=1
            last=-1
        last=max(last,r['confirm_row'])
        previous=r['building']
        r['cluster']=group
    return records


def package(tb,load,rows,z,P,y,dest):
    start,end=[time_label(tb.df.sim_time_s.iloc[i]).split(',')[0] for i in (rows[0],rows[-1])]
    det=tb.detect_anomalies(load,start,end)
    history=tb.get_model_track_record(load,start,end)
    signals=hvac_signal_changes(tb.df,rows,tb.signals,
                                {k:v.get("unit") for k,v in tb.dictionary['columns'].items()})
    tools={'history':history,'detector':det,'predictions':tb.predict_load(load,start,end),
           'shap':tb.get_shap_evidence(load,start,end)}
    obj={'tools':tools,'hvac_signals':signals,'knowledge':tb.knowledge}
    check_leaks(obj)
    content=json.dumps(obj,sort_keys=True,allow_nan=False)
    key=hashlib.sha256(content.encode()).hexdigest()[:20]
    (dest/(key+'.json')).write_text(content)
    return key,bool(det['events'])


def run(root,dest):
    dest.mkdir(exist_ok=False,parents=True)
    runs=pd.read_csv(root/'dev.csv')
    assert len(runs)==60
    records=[]
    controls=[]
    audit=[]
    for (building,model,seed),g in runs.groupby(['building','model','seed']):
        folder,alias=(w.BUILDINGS[0],'building_1') if building=='office' else (w.BUILDINGS[1],'building_2')
        tb=ToolBox(folder,alias,family=model,seed=int(seed),snapshot_root=root)
        val=np.flatnonzero((tb.labels=='val').to_numpy())
        days=((tb.df.sim_time_s.to_numpy()-3600)//86400-365)
        blocks=days[val]//28
        assert len(val)==1872 and np.all(np.isin(days[val]%28,range(14,20)))
        for r in g.itertuples():
            load=r.load
            _,y,P,_,_=tb._model(load)
            params=tb.rules[load]
            z=w.zscore(y[val],*P[val].T,w.W_MIN)
            events=w.detect_events(z,block_id=blocks,**params)
            assert np.isclose(len(events)/78,r.clean_fa_day)
            main=(model=='mlp' and seed==0)
            base=dict(building=building,model=model,seed=int(seed),load=load,primary=main,**params)
            audit.append(dict(**base,clean_days=78,alerts=len(events)))
            flagged=set()
            for s,e in events:
                confirm=s+params['d']-1
                assert confirm<e
                start=max(int(np.flatnonzero(blocks==blocks[s])[0]),confirm-23)
                positions=val[start:confirm+1]
                assert np.all(np.diff(positions)==1)
                key,alert=package(tb,load,positions,z,P,y,dest)
                assert alert
                flagged.update(days[val[s:e]])
                records.append(dict(**base,key=key,cycle=int(blocks[s]),start_row=int(positions[0]),
                    confirm_row=int(positions[-1]),confirmed=time_label(tb.df.sim_time_s.iloc[positions[-1]]),
                    observed_hours=len(positions),max_abs_z=float(np.max(abs(z[start:confirm+1])))))
            if not main:
                continue
            # These high-residual/rapid-weather/routine days are NOT false alarms.
            candidates=[]
            for day in np.unique(days[val]):
                loc=np.flatnonzero(days[val]==day)
                positions=val[loc]
                if day in flagged or w.detect_events(z[loc],**params):
                    continue
                temp=tb.df.outdoor_temperature_c.to_numpy()[positions]
                candidates.append(dict(day=day,rows=positions,peak=float(np.max(abs(z[loc]))),
                                       weather=float(np.ptp(temp)),mean=float(y[positions].mean())))
            for tag,order in [('high_residual','peak'),('temperature_swing','weather'),('high_load','mean')]:
                c=max(candidates,key=lambda a:(a[order],-a['day']))
                candidates=[a for a in candidates if a['day']!=c['day']]
                key,alert=package(tb,load,c['rows'],z,P,y,dest)
                assert not alert
                controls.append(dict(**base,key=key,day=c['day'],reason=tag,peak=c['peak'],
                                     weather=c['weather'],mean=c['mean']))
        print(building,model,seed,len(records),'cumulative alerts',flush=True)
    df=pd.DataFrame(groups(records))
    df.to_csv(dest/'alerts.csv',index=False)
    pd.DataFrame(audit).to_csv(dest/'replay.csv',index=False)
    pd.DataFrame(controls).to_csv(dest/'stress.csv',index=False)
    print(len(df),'alerts;',df.cluster.nunique(),'clusters;',df.primary.sum(),'primary;',len(controls),'stress windows')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--dest',type=Path,required=True)
    args=ap.parse_args()
    run(args.root,args.dest)
