"""Recompute paired development diagnostics, offline only. No test data, no API."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'src'))
from fidelity import cited_answer

ROOT = CODE.parent
DATA = ROOT/'06_Data'
DEST = ROOT/'09_Thesis'/'audit'
EVENTS = CODE/'experiments/results/dev_v2/events.csv'
RELAY = DATA/'wp2_relay_pilot'
REPLAY = DATA/'wp3_dev/replay_v1'
ORDER = [('R3','B'),('O1','A'),('R2','B'),('O1','B'),('R3','A'),('R2','A')]


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def paired(d):
    keys=['case','model','seed','rule','arm']
    levels=[sorted('OR'[i]+str(n) for i in range(2) for n in range(1,5)),
            ['mlp','linear_qr','lstm','lightgbm'],[0,1,2],['tuned','common'],['normal','fault']]
    expected=pd.MultiIndex.from_product(levels,names=keys)
    require(len(d)==len(expected) and not d.duplicated(keys).any()
            and expected.isin(pd.MultiIndex.from_frame(d[keys])).all(),'Missing or duplicated design cell')
    h=d.first_h
    require((h.isna()|h.between(1,96)).all() and ((d.events>0)==h.notna()).all(),'Invalid confirmation time')
    for name,mask in [('within_24',h.le(24)),('active_alarm',h.le(72)),('recovery_only',h.gt(72))]:
        require(d[name].eq(mask).all(),'Wrong endpoint: '+name)
    t=d.pivot(index=keys[:-1],columns='arm',values='active_alarm')
    t['fault_only']=t.fault & ~t.normal
    t['both']=t.fault & t.normal
    t['normal_only']=t.normal & ~t.fault
    by_case=t.groupby(['rule','model','case']).sum().astype(int)
    by_model=by_case.groupby(['rule','model']).sum()
    by_model['majority_cases']=(by_case.fault>=2).groupby(['rule','model']).sum()
    by_model['unanimous_cases']=(by_case.fault==3).groupby(['rule','model']).sum()
    delta=by_case.xs('tuned').fault.unstack('model')
    delta['gap']=delta.lightgbm-delta.mlp
    delta['gap_omitting_case_pp']=(delta.gap.sum()-delta.gap)*100/21
    return by_model,delta


def citation_audit():
    rows=[]
    matched={}
    for i,(case,condition) in enumerate(ORDER,1):
        file=RELAY/f'{i}.request.json'
        prompt=json.loads(file.read_text())
        msg=prompt['input'][0]['content']
        prefix,body=msg.split('## Evidence\n')
        evidence=json.loads(body.split('\n\n## Task')[0])
        require(('## Building knowledge' in prefix)==(condition=='B'),'Wrong knowledge assignment')
        identity=(prefix.split('## Building knowledge')[0],body,prompt['instructions'],prompt['model'])
        require(matched.setdefault(case,identity)==identity,'Mismatched pair')
        answer=RELAY/f'{i}.answer.json'
        attempt=RELAY/f'{i}.attempt'
        require(attempt.exists(),'Missing attempt')
        if not answer.exists():
            status='HTTP 401' if attempt.read_text().strip()=='HTTP 401' else 'no saved response'
            rows.append(dict(slot=i,case=case,condition=condition,status=status))
            continue
        r=json.loads(answer.read_text())
        digest=hashlib.sha256(json.dumps(prompt,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        require(digest==r['prompt_hash'],'Prompt digest mismatch')
        a=json.loads(r['text'])
        score=cited_answer(evidence,a)
        times=[v['time'] for v in evidence['hourly']]
        event_hours=set()
        for event in evidence['detection']['events']:
            event_hours.update(times[times.index(event['start']):times.index(event['end'])+1])
        verified=(score['n']==score['correct']==2 and score['matched_observed_median']
                  and score['reference_coverage']==1 and all(c['time'] in event_hours for c in a['citations']))
        rows.append(dict(slot=i,case=case,condition=condition,status=r['finish'],decision=a['decision'],
                         citation_pass=verified,tokens=r['usage']['total_tokens'],seconds=r['seconds']))
    return pd.DataFrame(rows)


def shortcut(table):
    sub=table.loc[table.group=='core'].copy()
    require(sub.id.is_unique and set(sub.expected)=={'retain','dismiss'},'Invalid core')
    y=sub.expected.eq('retain')
    out=[]
    for name,guess in [('detector',pd.Series(True,index=sub.index)),
                       ('load_only',sub.load.eq('heating_kw')),('dismiss_all',pd.Series(False,index=sub.index))]:
        out.append(dict(rule=name,n=len(sub),correct=int((guess==y).sum()),retained=int((guess&y).sum()),
                        dismissed_false=int((~guess&~y).sum())))
    return pd.DataFrame(out)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    m,c=paired(pd.read_csv(EVENTS))
    m.to_csv(DEST/'paired.csv')
    c.to_csv(DEST/'influence.csv')
    scores=citation_audit()
    scores.to_csv(DEST/'citations.csv',index=False)
    cases=pd.read_csv(REPLAY/'private_map.csv')
    for r in cases.itertuples():
        obj=json.loads((REPLAY/'inputs'/(r.id+'.json')).read_text())
        require(obj['tools']['predictions']['load']==r.load and obj['tools']['detector']['events'],
                'load or event mismatch')
    checks=shortcut(cases)
    checks.to_csv(DEST/'shortcut.csv',index=False)
    print(m.to_string(),c.round(2).to_string(),scores.to_string(index=False),checks.to_string(index=False),sep='\n')


if __name__=='__main__':
    main()
