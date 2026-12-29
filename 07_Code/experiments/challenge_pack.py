"""Assemble a blinded offline replay set. No network. Keep lookup table outside inputs."""
import json
from pathlib import Path
import random
import hashlib
import sys
import pandas as pd
import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'src'))
from context_builder import check_leaks
DATA=CODE.parent/'06_Data'
FP=DATA/'wp3_dev/challenge_v1'
TP=DATA/'dev_v2/dev_review'
OUT=DATA/'wp3_dev/replay_v1'


def save(item):
    check_leaks(item)
    assert item['tools']['detector']['events']
    sequence=item['tools']['predictions']['hourly']
    assert sequence[-1]['time']==item['tools']['detector']['events'][-1]['end']
    data=json.dumps(item,sort_keys=True,allow_nan=False,ensure_ascii=False)
    code=hashlib.sha256(data.encode()).hexdigest()[:20]
    (OUT/'inputs'/(code+'.json')).write_text(data)
    return code


def build():
    (OUT/'inputs').mkdir(exist_ok=True,parents=True)
    alarms=pd.read_csv(FP/'alerts.csv')
    audit=pd.read_csv(FP/'replay.csv')
    stress=pd.read_csv(FP/'stress.csv')
    keys=['model','seed','building','load']
    counts=alarms.groupby(keys).size().reindex(pd.MultiIndex.from_frame(audit[keys]),fill_value=0)
    assert len(audit)==60 and np.array_equal(counts.to_numpy(),audit.alerts)
    assert not set(alarms.key)&set(stress.key)
    for tab,flag in [(alarms,True),(stress,False)]:
        for r in tab.itertuples():
            p=FP/(r.key+'.json')
            assert hashlib.sha256(p.read_bytes()).hexdigest()[:20]==r.key
            obj=json.loads(p.read_text())
            assert bool(obj['tools']['detector']['events'])==flag
    # Prioritize the primary model; otherwise break ties by time, then fixed model order.
    rep=alarms.sort_values(['cluster','primary','confirm_row','model','seed','load'],
                           ascending=[True,False,True,True,True,True]).drop_duplicates('cluster')
    assert rep.primary.sum()==alarms.primary.sum()
    rep.to_csv(OUT/'cluster_representatives.csv',index=False)
    rows=[]
    for r in rep.itertuples():
        item=json.loads((FP/(r.key+'.json')).read_text())
        rows.append(dict(id=save(item),expected='dismiss',source=str(r.cluster),
                         group='core' if r.primary else 'extension',load=r.load,model=r.model,seed=r.seed))
    for r in pd.read_csv(TP/'alarm_map.csv').itertuples():
        if r.arm!='fault' or not r.alarm:
            continue
        p=TP/'at_alarm'/r.key
        tools=json.loads((p/'tools.json').read_text())
        raw=json.loads((p/'evidence.json').read_text())
        knowledge=json.loads(json.loads((p/'B.json').read_text())[1]['content'].split('## Building knowledge\n')[1].split('\n\n## Evidence')[0])
        item=dict(tools=tools,hvac_signals=raw['hvac_signals'],knowledge=knowledge)
        rows.append(dict(id=save(item),expected='retain',source=r.case,group='core',load=raw['load'],model=r.model,seed=r.seed))
    random.Random(42).shuffle(rows)
    table=pd.DataFrame(rows)
    assert table.id.is_unique
    table.to_csv(OUT/'private_map.csv',index=False)
    for group,sub in table.groupby('group'):
        sub[['id']].to_csv(OUT/(group+'.csv'),index=False)
    print(pd.crosstab(table.group,table.expected))


if __name__=='__main__':
    build()
