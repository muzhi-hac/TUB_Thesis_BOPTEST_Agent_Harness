"""Re-score archived development logs without network access. No blind labels."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import fidelity as f

OUT=ROOT/'experiments/results'
WP2=ROOT/'wp2'
WP3=ROOT/'wp3/harness'


def citation_controls():
    counts=[]
    for p in sorted((WP2/'bundles').glob('case_*.json')):
        b=json.loads(p.read_text())
        idx=f.evidence_index(b)
        for i,row in enumerate(b['hourly']):
            cid=f'H{i:03d}.observed'
            x=row['observed']-row['p50']
            ref=dict(idx[cid],id=cid,vs_p50='above' if x>0 else 'below' if x<0 else 'equal')
            for tag,change in [('correct',{}),('variable',dict(variable=b['load']+'.p50')),
                               ('unit',dict(unit='kWh')),('time',dict(time=b['hourly'][i-1]['time'])),
                               ('value',dict(value=ref['value']+1)),('direction',dict(vs_p50='equal' if x else 'below'))]:
                verdict=f.check_citations(b,[dict(ref,**change)])
                counts.append((tag,verdict['correct']))
    return pd.DataFrame(counts,columns=['control','accepted']).groupby('control').accepted.agg(['sum','count'])


def detector(row, log):
    for e in log:
        if e.get('type')!='tool' or e.get('name')!='detect_anomalies' or not e.get('ok'):
            continue
        a=e['args']
        if a.get('load')!=row.load or a.get('start')!=row.day+' 00:00' or a.get('end')!=row.day+' 23:00':
            continue
        return bool(e['output']['events'])
    return None


def summary():
    d=pd.read_csv(WP3/'runs_all.csv')
    det={}
    for r in d.itertuples():
        doc=json.loads((WP3/r.config/(r.case_id+'.json')).read_text())
        hit=detector(r,doc['log'])
        if hit is None:
            continue
        if r.case_id in det and det[r.case_id]!=hit:
            raise ValueError('inconsistent detector')
        det[r.case_id]=hit
    d['alarm']=d.case_id.map(det)
    d['positive']=d.stratum.eq('synthetic_fault')
    judged=d.stop.eq('answered') & d.verdict.isin(['NO_ANOMALY','EQUIPMENT_SUSPECTED','NORMAL_EXPLAINED'])
    d['failed']=~judged
    # An undecided case reverts to detector; no credit for silencing by failure.
    d['escalate']=~judged | d.verdict.eq('EQUIPMENT_SUSPECTED')
    rows=[]
    for name,g in [('detector',d[d.config=='vanilla'].assign(escalate=True,failed=False)),*list(d.groupby('config'))]:
        a=g[g.alarm.eq(True)]
        tp=int((a.positive & a.escalate).sum())
        fp=int((~a.positive & a.escalate).sum())
        nt=int(a.positive.sum())
        nf=len(a)-nt
        npos=int(g.loc[g.alarm.notna(),'positive'].sum())
        rows.append(dict(method=name,total=len(g),missing_detector=int(g.alarm.isna().sum()),
                         undecided_all=int(g.failed.sum()),undecided_alerts=int(a.failed.sum()),
                         base_tp=nt,base_fp=nf,kept_tp=tp,kept_fp=fp,
                         reduction=1-fp/nf if nf else None,retention=tp/nt if nt else None,
                         pipeline_recall=tp/npos if npos else None))
    return pd.DataFrame(rows)


if __name__=='__main__':
    control=citation_controls()
    control.to_csv(OUT/'wp2_citation_controls.csv')
    print(control)
    trials=pd.concat([pd.read_csv(WP2/name) for name in ['runs.csv','runs_extended.csv']])
    trial=trials.groupby('condition').agg(attempts=('case_id','size'),answers=('fidelity_n_claims','count'),
          legacy_fidelity=('fidelity_fidelity','mean'),seconds=('latency_s','mean'))
    trial.to_csv(OUT/'wp2_archive_debug.csv')
    print(trial)
    runs=summary()
    runs.to_csv(OUT/'wp3_archive_debug.csv',index=False)
    print(runs.to_string(index=False))
