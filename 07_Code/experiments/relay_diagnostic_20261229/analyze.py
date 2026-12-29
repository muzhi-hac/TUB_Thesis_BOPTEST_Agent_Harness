import json,sys,csv,statistics as st
from pathlib import Path
from collections import Counter
out=Path(sys.argv[1])
rows=list(map(json.loads,(out/'requests.jsonl').read_text().splitlines()))
plan=list(map(lambda x:(x['group'],x['i'],x['sha256']),json.loads((out/'plan.json').read_text())))
assert len(set(plan))==100
for r in rows:
    assert (r['group'],r['i'],r['sha256']) in plan
    r['flags']=[]
    if not r['ok']:r['flags'].append('request_failed')
    for name in ('model_match','effort_match'):
        if r[name]!='match':r['flags'].append(name+'_'+r[name])
    a,b=r['input_tokens'],r['cached_tokens']
    if not r['x_request_id']:r['flags'].append('no_request_id')
    if b is None:r['flags'].append('cache_missing')
    if a is not None and b is not None and b>a:r['flags'].append('cache_gt_input')
    if r['group'] in ('repeat','short') and ((a or 0)>100 or (b or 0)>0):r['flags'].append('short_unusual')
    if r['group']=='wp3' and r['correct']:
        try:
            day=f"Apr {r['i']+1:02}"
            exp={'date':day} if r['i']%4==0 else dict(load='heating_kw',start=day+' 00:00',end=day+' 23:00')
            r['correct']=json.loads(r['calls'][0][1])==exp
        except Exception:r['correct']=False
    if r['correct'] is False:r['flags'].append('answer_or_args')
    if r['group']=='wp2' and not r['answer'].strip():r['flags'].append('empty')
    r['flags']=';'.join(r['flags'])
    r['answer_chars']=len(r['answer'])
assert len(set((x['group'],x['i']) for x in rows))==len(rows)
def summary(s):
    ids=set(x['x_request_id'] for x in s if x['x_request_id'])
    print('n',len(s),'http',dict(Counter(x['http_status'] for x in s)),'IDs',len(ids),'models',dict(Counter(x['returned_model'] for x in s)),'effort',dict(Counter(x['returned_effort'] for x in s)))
    print('flags',dict(Counter(x['flags'] for x in s)))
    for g in ['short','repeat','length','wp2','wp3']:
        t=[x for x in s if x['group']==g]
        if not t:continue
        a=[x['input_tokens'] for x in t if x['input_tokens']!=None]
        print(g,len(t),sum(x['ok'] for x in t),'checked',sum(x['correct'] is True for x in t),'in',min(a or [0]),max(a or [0]),'cache+',sum((x['cached_tokens'] or 0)>0 for x in t),'missing',sum(x['cached_tokens']==None for x in t),'median_s',round(st.median(x['seconds'] for x in t),2))
    for k in ['input_tokens','output_tokens','cached_tokens','reasoning_tokens']:
        print(k,sum(x[k] or 0 for x in s),'available',sum(x[k]!=None for x in s))
    for g in ['short','repeat','wp3']:
        print(g,'inputs',dict(Counter(x['input_tokens'] for x in s if x['group']==g)))
    for n in ['16','128','512','1536','4096']:
        print(n,[x['input_tokens'] for x in s if x['group']=='length' and x['source']==n])
    print('repeat: distinct payloads / answers',len({r['sha256'] for r in s if r['group']=='repeat'}),len({r['answer'] for r in s if r['group']=='repeat'}))
    print('wp2 nonempty',sum(r['answer_chars']>0 for r in s if r['group']=='wp2'))
summary(rows)
if len(rows)==100:
    cols=[k for k in rows[0] if k not in ('answer','calls','types')]
    for name,data in [('metrics',rows),('flagged',[r for r in rows if r['flags']])]:
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
            w.writeheader();w.writerows(data)
