"""Integrity checks on the synchronized development outputs. Never calls an LLM."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'06_Data/dev_v2'
pairs=ROOT/'paired_dev'
review=ROOT/'dev_review'
entries=[]
for p in sorted(pairs.glob('*/checked.json')):
    info=json.loads(p.read_text())
    assert info['split']=='val'
    for tag in ('normal','fault'):
        assert info[tag+'_sha256']==hashlib.sha256((p.parent/(tag+'.csv')).read_bytes()).hexdigest()
    entries.append(info['id'])
assert len(set(entries))==8
scores=pd.read_csv(review/'events.csv')
for stage,filename in [('first_day','private_map.csv'),('at_alarm','alarm_map.csv')]:
    records=pd.read_csv(review/filename)
    assert not records.duplicated(['case','arm']).any()
    for fid,g in records.groupby('case'):
        assert set(g.arm)=={'normal','fault'} and g.stop_h.nunique()==1
    for row in records.itertuples():
        loc=review/stage/row.key
        def read(name):
            return json.loads((loc/(name+'.json')).read_text())
        a,b=read('A'),read('B')
        assert a[0]==b[0] and a[1]['content'].split('## Evidence')[-1]==b[1]['content'].split('## Evidence')[-1]
        assert '## Building knowledge' not in a[1]['content'] and '## Building knowledge' in b[1]['content']
        ev,tools=read('evidence'),read('tools')
        assert ev['window']['hours']==min(24,row.stop_h)
        assert row.alarm==bool(tools['detector']['events'])==bool(ev['detection']['events'])
        assert len(tools['predictions']['hourly'])==len(ev['hourly'])
        for left,right in zip(ev['hourly'],tools['predictions']['hourly']):
            assert all(left[k]==right[k] for k in ('time','observed','p10','p50','p90'))
        expected=scores[(scores.case==row.case)&(scores.model==row.model)&(scores.seed==row.seed)&
                        (scores.rule=='tuned')&(scores.arm==row.arm)].iloc[0]
        if stage=='first_day':
            assert row.alarm==expected.within_24
        elif row.arm=='fault':
            assert expected.first_h==row.stop_h and row.stop_h<=72
    print(stage,len(records),'validated packages')
