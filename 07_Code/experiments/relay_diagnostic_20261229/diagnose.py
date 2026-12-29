"""100 HTTP diagnostics on dev inputs, no follow-ups, no retries. Run from repo root with thesis Python and LLM_API_KEY."""
import concurrent.futures as cf,sys,os,time,datetime as dt,json,random,hashlib,threading,re
from pathlib import Path
import requests
sys.path.insert(0,'07_Code/src')
from agent_tools import TOOL_SPECS
from llm_client import _audit_entry
out=Path(sys.argv[1])
model='gpt-6.1-sol'
endpoint=os.getenv('LLM_BASE_URL', '').rstrip('/') + '/responses'
rng=random.Random(20261229)
jobs=[]
def add(group,i,msg,expected=None,name=None):
    if isinstance(msg,str):msg=[dict(role="user",content=msg)]
    body=dict(model=model,reasoning=dict(effort="medium"),stream=True,
              instructions="\n".join(x["content"] for x in msg if x["role"]=="system"),
              input=[x for x in msg if x["role"]=="user"],
              max_output_tokens=4000 if group=="wp2" else 700)
    if group=="wp3":
        body.update(tools=[dict(type="function",**x) for x in TOOL_SPECS])
    raw=json.dumps(body,ensure_ascii=False).encode()
    assert not re.search(rb'sk-[\w-]{20,}|Bearer |[\w.]+@[\w.]+\.',raw)
    jobs.append((dict(group=group,i=i,source=name,expected=expected,body_bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),raw))
cases=sorted(Path('07_Code/wp2/prompts').glob('case_*_shap_only.json'))
selected=rng.sample(cases,10)
lengths=[16,128,512,1536,4096]*4
rng.shuffle(lengths)
for i in range(20):
    start=len(jobs)
    add('short',i,f'Return only the integer sum {17+i}+26.',str(43+i))
    add('repeat',i,'Return only the integer sum 73+24.','97')
    add('length',i,'Ignore padding and reply only 42. Padding:'+' x'*lengths[i],'42',str(lengths[i]))
    path=selected[i//2]
    if i%2:path=path.with_name(path.name.replace('shap_only','knowledge'))
    add('wp2',i,json.loads(path.read_text()),name=path.name)
    day=f'Apr {i+1:02}'
    tool=['get_daily_overview','predict_load','detect_anomalies','get_shap_evidence'][i%4]
    args={'date':day} if i%4==0 else dict(load='heating_kw',start=day+' 00:00',end=day+' 23:00')
    add('wp3',i,f'Call {tool} exactly once with these parameters: {json.dumps(args)}. Do not answer in text.',tool)
    order=jobs[start:];rng.shuffle(order);jobs[start:]=order
assert len(jobs)==100
(out/'plan.json').write_text(json.dumps([x for x,y in jobs],indent=2))
if '--live' not in sys.argv: print('dry run',len(jobs));sys.exit()
key=os.environ.pop('LLM_API_KEY')
stop=threading.Event()
def run(job):
    meta,raw=job
    if stop.is_set():return None
    t=time.monotonic();status=rid=None;data={};error=None
    row=dict(meta,utc=dt.datetime.now(dt.timezone.utc).isoformat())
    try:
        with requests.Session() as session:
            session.trust_env=False
            with session.post(endpoint,data=raw,headers={'Content-Type':'application/json','Authorization':'Bearer '+key,'User-Agent':'thesis-llm-client/0.2'},stream=True,allow_redirects=False,timeout=(10,100)) as r:
                status=r.status_code;rid=r.headers.get('x-request-id')
                if status in [401,402,403,429]:stop.set()
                if status!=200:raise ValueError('http')
                if 'text/event-stream' in r.headers.get('Content-Type',''):
                    for line in r.iter_lines():
                        if not line.startswith(b'data:'):continue
                        part=line[5:].strip()
                        if part==b'[DONE]':break
                        event=json.loads(part)
                        if event.get('type') in ('response.completed','response.incomplete','response.failed','error'):
                            data=event.get('response') or {}
                            if event['type']!='response.completed':error=event['type']
                            break
                else:data=r.json()
                if not data or data.get('status') in ('incomplete','failed'):error=error or 'not_completed'
    except Exception as exc:error=type(exc).__name__
    row.update(_audit_entry(1,'/responses',True,status,rid,model,'medium',data,ok=not error,error=error))
    usage=data.get('usage') or {}
    row['reasoning_tokens']=(usage.get('output_tokens_details') or {}).get('reasoning_tokens')
    row['seconds']=round(time.monotonic()-t,3)
    row['response_id']=data.get('id')
    items=data.get('output') or []
    row['answer']=''.join(c.get('text','') for x in items if x.get('type')=='message' for c in x.get('content',[]) if c.get('type')=='output_text')
    calls=[(x.get('name'),x.get('arguments')) for x in items if x.get('type')=='function_call']
    row['calls']=calls
    row['types']=[x.get('type') for x in items]
    row['correct']=None
    if meta['group']=='wp3':
        row['correct']=len(calls)==1 and calls[0][0]==meta['expected']
    elif meta['expected']:row['correct']=row['answer'].strip()==meta['expected']
    return json.dumps(row,ensure_ascii=False).replace(key,'[redacted]')
with (out/'requests.jsonl').open('x') as f,cf.ThreadPoolExecutor(max_workers=4) as pool:
    for chunk in [jobs[:5],jobs[5:]]:
        for fut in cf.as_completed([pool.submit(run,j) for j in chunk]):
            line=fut.result()
            if line:print(line,file=f,flush=True)
        if stop.is_set():break
        if len(chunk)==5 and sum(json.loads(l)['ok'] for l in (out/'requests.jsonl').read_text().splitlines())<4:break
