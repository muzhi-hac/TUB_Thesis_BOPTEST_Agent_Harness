"""Six-slot WP2 pilot, opt-in transmission to the requested relay; no automatic retries."""
import argparse
import json
import os
import time
from pathlib import Path
import requests
import pandas as pd
from local_explain import DATA, REVIEW, jobs, digest, assess
from llm_client import read_stream

ROOT = DATA/'wp2_relay_pilot'
MODEL = 'gpt-6.1-sol'
API = os.getenv('LLM_BASE_URL', '').rstrip('/') + '/responses'
ORDER = [('R3','B'),('O1','A'),('R2','B'),('O1','B'),('R3','A'),('R2','A')]


def plan():
    cases={}
    for stage,r,cond,b,msg in jobs():
        if stage!='at_alarm' or not r.alarm or r.arm!='fault':
            continue
        assert r.case in ('R3','O1','R2') and r.stop_h=={'O1':41,'R2':17,'R3':40}[r.case]
        rows=b['hourly']
        assert rows and b['detection']['events']
        msg[-1]['content'] += ('\nUse H000.observed and H000.p50 as the ID format, replacing 000 by the '
                             'actual zero-based index. Copy the weekday after the comma exactly. '
                             'Cite a record from within the alarm. No Markdown fences.')
        body=dict(model=MODEL,input=msg[1:],instructions=msg[0]['content'],max_output_tokens=1400,stream=True)
        cases[(r.case,cond)]=(b,body)
    assert set(cases)==set(ORDER)
    for case in ['R3','R2','O1']:
        a,b=[cases[case,c][1]['input'][0]['content'] for c in 'AB']
        assert a.split('## Evidence')[1]==b.split('## Evidence')[1]
        assert a.split('## Evidence')[0]==b.split('## Building knowledge')[0]
    return cases


def get_key():
    if os.getenv('LLM_API_KEY'):
        return os.environ['LLM_API_KEY'].strip()
    raise SystemExit("Set LLM_API_KEY for live calls")


def request_one(session,key,payload):
    t=time.perf_counter()
    with session.post(API,json=payload,timeout=(10,200),allow_redirects=False,
                      headers={'Authorization':'Bearer '+key,'User-Agent':'thesis-pilot/1.0'},
                      stream=True) as res:
        if res.status_code!=200:
            raise RuntimeError('HTTP '+str(res.status_code))
        if 'text/event-stream' in res.headers.get('Content-Type',''):
            response=read_stream(res.iter_lines())
        else:
            response=res.json()
    text=''.join(part['text'] for m in response.get('output',[]) if m.get('type')=='message'
                 for part in m.get('content',[]) if part.get('type')=='output_text')
    if key in text:
        raise ValueError('unsafe response')
    return dict(text=text,model=response.get('model'),finish='stop' if response.get('status')=='completed' else 'other',
                seconds=round(time.perf_counter()-t,2),usage=response.get('usage'),prompt_hash=digest(payload))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true')
    args=ap.parse_args()
    cases=plan()
    ROOT.mkdir(exist_ok=True,parents=True)
    for i,item in enumerate(ORDER,1):
        evidence,payload=cases[item]
        f=ROOT/f'{i}.request.json'
        if f.exists() and digest(json.loads(f.read_text()))!=digest(payload):
            raise SystemExit('Prompt changed; review manually.')
        f.write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print('6 paired requests prepared: O1 / R2 / R3. No blind data.')
    key=None
    rows=[]
    with requests.Session() as s:
        s.trust_env=False
        # Keep slot IDs stable; complete R3 before spending the remaining budget.
        for i in (1,5,2,4,3,6):
            case,cond=ORDER[i-1]
            evidence,payload=cases[case,cond]
            marker=ROOT/f'{i}.attempt'
            answer=ROOT/f'{i}.answer.json'
            if not answer.exists() and args.live and not marker.exists():
                key=key or get_key()
                if not key:raise SystemExit('Missing key')
                marker.touch(exist_ok=False)
                print('Submitting slot',i,case,cond,flush=True)
                try:
                    record=request_one(s,key,payload)
                except Exception as exc:
                    reason=str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith('HTTP ') else type(exc).__name__
                    marker.write_text(reason)
                    print('Stopped:',reason,'No automatic retry.')
                    break
                answer.write_text(json.dumps(record,ensure_ascii=False))
            if answer.exists():
                record=json.loads(answer.read_text())
                assert record['prompt_hash']==digest(payload)
                scores=assess(evidence,record)
                rows.append(dict(case=case,condition=cond,model=record['model'],seconds=record['seconds'],
                                 tokens=(record.get('usage') or {}).get('total_tokens'),**scores))
                print(case,cond,scores['decision'],'linked',scores['linked'])
                pd.DataFrame(rows).to_csv(ROOT/'scores.csv',index=False)
    print('Completed',len(rows),'of 6. Directory:',ROOT)


if __name__=='__main__':
    main()
