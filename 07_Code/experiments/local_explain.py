"""Loopback-only, blinded development pilot on the paired_review outputs."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'src'))
from fidelity import cited_answer

DATA=CODE.parent/'06_Data'
ROOT=DATA/'wp23_local'
REVIEW=DATA/'dev_v2/dev_review'
URL='http://127.0.0.1:18764'
MAP={'at_alarm':'alarm_map.csv','first_day':'private_map.csv'}
INSTRUCTION="""
Use short English prose (at most 110 words) in explanation. Use exactly two citations:
one observed hour representative of the deviation or typical operation and the same hour's p50.
Include both literal IDs in the explanation. Add a separate top-level field "decision" with
exactly one of "inspect", "routine", "uncertain". Inspect means evidence suggests an equipment
or control problem. Routine means expected operation or forecast error. Do not infer the
decision solely from the detector. Add "primary_check" with a specific component or schedule
to check next. If uncertain, say what would resolve it. Do not name the input condition.
"""


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def infer(messages):
    with requests.Session() as s:
        s.trust_env=False
        model=s.get(URL+'/v1/models',timeout=10,allow_redirects=False).json()['data'][0]['id']
        params=dict(model=model,temperature=0,seed=42,max_tokens=640,response_format={'type':'json_object'},
                    stream=False,chat_template_kwargs={'enable_thinking':False})
        t=time.perf_counter()
        r=s.post(URL+'/v1/chat/completions',json=dict(params,messages=messages),
                 timeout=300,allow_redirects=False)
        r.raise_for_status()
        out=r.json()
        choice=out['choices'][0]
        return dict(seconds=round(time.perf_counter()-t,3),params=params,usage=out['usage'],
                    finish=choice['finish_reason'],text=choice['message']['content'],prompt_hash=digest(messages))


def assess(b,record):
    try:
        answer=json.loads(record['text'])
        check=cited_answer(b,answer)
        valid=(record['finish']=='stop' and answer.get('decision') in ['routine','inspect','uncertain']
               and isinstance(answer.get('primary_check'),str) and bool(answer['primary_check'].strip())
               and check['n']==2 and bool(answer['explanation'].strip()))
        return dict(schema=valid,decision=answer['decision'] if valid else 'invalid',n=check['n'],
                    correct=check['correct'],linked=bool(valid and check['matched_observed_median']
                    and check['reference_coverage']==1),errors=json.dumps(check['errors']))
    except (KeyError,ValueError,TypeError,AttributeError):
        return dict(schema=False,decision='invalid',n=0,correct=0,linked=False,errors='invalid schema')


def jobs():
    rng=random.Random(20261212)
    for stage,filename in MAP.items():
        rows=list(pd.read_csv(REVIEW/filename).itertuples())
        rng.shuffle(rows)
        for i,r in enumerate(rows):
            folder=REVIEW/stage/r.key
            evidence=json.loads((folder/'evidence.json').read_text())
            a,b=[json.loads((folder/(cond+'.json')).read_text()) for cond in 'AB']
            assert a[0]==b[0] and a[1]['content'].split('## Evidence')[1]==b[1]['content'].split('## Evidence')[1]
            for cond in ('BA' if i%2 else 'AB'):
                messages=a if cond=='A' else b
                messages[-1]['content']+=INSTRUCTION
                yield stage,r,cond,evidence,messages


def main():
    dest=ROOT/'wp2'
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for stage,r,cond,b,msg in jobs():
        path=dest/(stage+'_'+r.key+'_'+cond+'.json')
        if not path.exists():
            record=infer(msg)
            path.with_suffix('.tmp').write_text(json.dumps(record,ensure_ascii=False))
            path.with_suffix('.tmp').replace(path)
        record=json.loads(path.read_text())
        assert record['prompt_hash']==digest(msg)
        scores=assess(b,record)
        rows.append(dict(stage=stage,case=r.case,arm=r.arm,key=r.key,condition=cond,alarm=r.alarm,
                         seconds=record['seconds'],tokens=record['usage']['total_tokens'],**scores))
        print(len(rows),stage,r.case,r.arm,cond,scores['decision'],scores['linked'],record['seconds'],flush=True)
        pd.DataFrame(rows).to_csv(ROOT/'wp2_runs.csv',index=False)


if __name__=='__main__':
    main()
