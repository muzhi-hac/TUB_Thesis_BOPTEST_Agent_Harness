"""WP1 physical pilots -> WP2 blinded prompts and WP3 frozen tool traces. No network."""
import argparse
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import run_wp1_full as w
from wp1_bundle import load_bundle
from agent_tools import ToolBox
from evidence import build_bundle,time_label
from prompts import cited_messages,relevant_dictionary
from context_builder import check_leaks


def scoring(root, cases, dest):
    results=[]
    models=pd.read_csv(root/'dev.csv')
    for (building,load), sub in models.groupby(['building','load']):
        if load=='hvac_electric_kw':
            continue
        folder=next(f for f in w.BUILDINGS if f.startswith(building+'_'))
        df,labels,X,day,hour=w.load_building(folder)
        va=(labels=='val').to_numpy()
        idx=pd.Index(df.sim_time_s[va])
        y=np.maximum(0,df[load].to_numpy()[va])
        for spec in sub.itertuples():
            m,meta=load_bundle(root/spec.bundle,X.columns)
            pred=w._predict(m,spec.model,X[va],X)
            P,_=w.calibration.grouped(y,pred,w.ACTIVE_KW,day[va]//28)
            for path in cases:
                fid=path.name
                if fid.startswith('O')!=(building=='office') or (fid=='O4')!=(load=='cooling_kw'):
                    continue
                info=json.loads((path/'checked.json').read_text())
                data=pd.read_csv(path/'loads.csv')
                loc=idx.get_indexer(data.time)
                assert info['split']=='val' and len(loc)==96 and loc.min()>=0 and np.all(np.diff(loc)==1)
                for setting,kdg in [('tuned',meta['kdg']),('common',[2.,3,6])]:
                    for arm in ['normal','fault']:
                        obs=np.maximum(data[arm+'_'+load].to_numpy(),0)
                        z=w.zscore(obs,*P[loc].T,meta['width_floor'])
                        ev=w.detect_events(z,*kdg)
                        first=ev[0][0]+kdg[1] if ev else None
                        results.append(dict(case=fid,model=spec.model,seed=spec.seed,arm=arm,rule=setting,
                            k=kdg[0],d=kdg[1],g=kdg[2],first_h=first,events=len(ev),
                            active_alarm=first is not None and first<=72,
                            within_24=first is not None and first<=24,
                            recovery_only=first is not None and first>72,
                            diff_kwh=info[load]['delta_kwh'],recovery_kwh=info[load]['recovery_delta_kwh']))
    table=pd.DataFrame(results)
    assert len(table)==len(cases)*48
    table.to_csv(dest/'events.csv',index=False)
    print(table.groupby(['rule','arm','model'])[['active_alarm','within_24','recovery_only']].sum())


def prepare(root,cases,dest,anchored=False):
    table = pd.read_csv(dest/"events.csv")
    family=pd.read_csv(root/'summary.csv',index_col=0).query('provisional == True').index.item()
    manifest=[]
    for path in cases:
        fid=path.name
        folder=w.BUILDINGS[0 if fid.startswith('O') else 1]
        alias='building_1' if fid.startswith('O') else 'building_2'
        load='cooling_kw' if fid=='O4' else 'heating_kw'
        stop=24
        if anchored:
            r=table[(table.case==fid)&(table.arm=='fault')&(table.rule=='tuned')&
                    (table.model==family)&(table.seed==0)].iloc[0]
            if not r.active_alarm:
                continue
            stop=int(r.first_h)
        for arm in ['normal','fault']:
            tb=ToolBox(folder,alias,family=family,seed=0,snapshot_root=root,pair_dir=path,arm=arm)
            m,y,P,_,_=tb._model(load)
            rows=tb.pair_rows[max(0,stop-24):stop]
            begin,end=[time_label(tb.df.sim_time_s.iloc[i]).split(',')[0] for i in [rows[0],rows[-1]]]
            events=tb.detect_anomalies(load,begin,end)
            history=tb.get_model_track_record(load,begin,end)
            shap=tb.get_shap_evidence(load,begin,end)
            z=w.zscore(y[rows],*P[rows].T,w.W_MIN)
            ev=w.detect_events(z,**tb.rules[load])
            if anchored and arm=='fault' and not ev:
                raise ValueError("Alarm not reproducible with information at confirmation")
            units={k:v.get('unit') for k,v in tb.dictionary['columns'].items()}
            bundle=build_bundle(building_alias=alias,load=load,df=tb.df,rows=rows,y=y[rows],P=P[rows],z=z,
                                events=ev,shap_top=shap['top_features'],signal_cols=tb.signals,
                                units=units,detection_params=tb.rules[load])
            bundle.pop('bundle_hash')
            bundle['attribution_scope']=shap['explains']
            check_leaks(bundle)
            key=hashlib.sha256(json.dumps(bundle,sort_keys=True,allow_nan=False).encode()).hexdigest()[:20]
            out=dest/("at_alarm" if anchored else "first_day")/key
            out.mkdir(parents=True,exist_ok=True)
            (out/'evidence.json').write_text(json.dumps(bundle,indent=1,allow_nan=False))
            for condition,knowledge in [('A',None),('B',tb.knowledge)]:
                msgs=cited_messages(bundle,relevant_dictionary(tb.dictionary,bundle),knowledge)
                (out/(condition+'.json')).write_text(json.dumps(msgs,indent=1))
            traces={'history':history,'detector':events,'predictions':tb.predict_load(load,begin,end),'shap':shap}
            (out/'tools.json').write_text(json.dumps(traces,allow_nan=False))
            manifest.append(dict(key=key,case=fid,arm=arm,model=family,seed=0,stop_h=stop,alarm=bool(ev)))
    pd.DataFrame(manifest).to_csv(dest/('alarm_map.csv' if anchored else 'private_map.csv'),index=False)
    print(len(manifest),'evidence packages', 'at confirmation' if anchored else 'first day',family)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--pairs',type=Path,required=True)
    args=parser.parse_args()
    cases=sorted(f.parent for f in args.pairs.glob('*/checked.json'))
    if not cases:
        raise ValueError('No checked pairs yet')
    args.dest.mkdir(parents=True,exist_ok=True)
    scoring(args.root,cases,args.dest)
    prepare(args.root,cases,args.dest)
    prepare(args.root,cases,args.dest,anchored=True)
