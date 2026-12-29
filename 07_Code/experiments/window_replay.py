"""Local WP3 integration test on matched development inputs. No API and no outcome labels."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'src'))
import agent
import harness
from context_builder import check_leaks

BASE = CODE.parent/'06_Data/wp3_dev/matched_dev_v1'
CONFIGS = ('vanilla','H1','Triage','H1+Triage')
TOOLS = {'predict_load':'predictions','detect_anomalies':'detector',
         'get_shap_evidence':'shap','get_model_track_record':'history',
         'get_building_context':'knowledge','get_hvac_signals':'hvac_signals'}


class Window:
    """Read only immutable snapshots. No arbitrary ranges, file names or labels."""
    def __init__(self,path):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()[:20]!=path.stem:
            raise ValueError('Snapshot digest mismatch')
        obj=json.loads(raw)
        check_leaks(obj)
        if set(obj)!={'knowledge','hvac_signals','tools'} or set(obj['tools'])!={'predictions','detector','history','shap'}:
            raise ValueError('Unexpected fields')
        self.values=dict(obj['tools'],knowledge=obj['knowledge'],hvac_signals={'signals':obj['hvac_signals']})
        hourly=self.values['predictions']['hourly']
        event=self.values['detector']['events'][0]
        if (event['start'],event['end'])!=(hourly[0]['time'],hourly[-1]['time']):
            raise ValueError('Unexpected horizon')
        self.task=('Review the '+self.values['predictions']['load']+' alert from '+event['start']+
                   ' to '+event['end']+'. All tools are limited to this interval. Assess the evidence and recommend checks.')

    def __getattr__(self,name):
        if name not in TOOLS:
            raise AttributeError(name)
        return lambda: self.values[TOOLS[name]]


def configuration(name):
    if name not in CONFIGS:
        raise ValueError(name)
    cfg=harness.CONFIGS[name]
    specs=[dict(name=s['name'],description='For the fixed alert window only: '+{
        'detector':'detector thresholds and events','predictions':'hourly observations and quantiles',
        'shap':'input contributions to the raw median head','history':'normal model error on other validation cycles',
        'knowledge':'building and control documentation','hvac_signals':'HVAC measurements and previous-week summaries'
        }[TOOLS[s['name']]],parameters=dict(type='object',properties={},additionalProperties=False))
        for s in cfg['tools'] if s['name'] in TOOLS]
    return dict(cfg,tools=specs)


def route(result):
    """Structured verdicts only. Unclassified vanilla responses require separate adjudication."""
    if result['stop']!='answered':
        return 'review'
    verdict=harness.parse_verdict(result['final'])
    if verdict in harness.VERDICTS[:2]:
        return 'dismiss'
    if verdict==harness.VERDICTS[2]:
        return 'retain'
    return 'review'


def probe(window,name,mode='complete'):
    cfg=configuration(name)
    names=[s['name'] for s in cfg['tools']]
    calls=0
    def transport(path,body,timeout):
        nonlocal calls
        calls+=1
        assert [t['name'] for t in body['tools']]==names
        if mode=='timeout':
            raise TimeoutError('fixture timeout')
        if calls==1:
            requests=names if mode=='complete' else ['get_model_track_record','get_daily_overview','predict_load']
            return {'output':[dict(type='function_call',name=n,call_id=str(i),
                     arguments='{"end":"next day"}' if n=='predict_load' and mode=='bounds' else '{}')
                     for i,n in enumerate(requests)]}
        # Deliberately scripted format probe, NOT a model verdict.
        text=('Verdict: insufficient evidence\nObservations:\n- Review the interval [detect_anomalies]\n'
              'Alternative explanations: model error\nUncertainty: unresolved\nRecommended checks: review')
        return {'output':[{'type':'message','content':[{'type':'output_text','text':text}]}]}
    with patch.dict(os.environ,LLM_MODEL='offline-probe'),patch.object(agent.llm_client,'_post',transport):
        result=agent.run(window.task,window,config=cfg,max_revisions=0)
    return result


def run():
    with (BASE/'queue.csv').open() as f:
        keys=[r['key'] for r in csv.DictReader(f)]
    assert len(set(keys))==len(keys)==7
    rows=[]
    for key in keys:
        assert re.fullmatch('[a-f0-9]{20}',key)
        window=Window(BASE/'inputs'/(key+'.json'))
        for name in CONFIGS:
            result=probe(window,name)
            hits=[e for e in result['log'] if e['type']=='tool']
            assert result['stop']=='answered' and route(result)=='review'
            assert all(e['ok'] and e['output']==window.values[TOOLS[e['name']]] for e in hits)
            history=name in ('H1','H1+Triage')
            assert len(hits)==5+history
            bound=probe(window,name,'bounds')
            status=[e['ok'] for e in bound['log'] if e['type']=='tool']
            assert status==[history,False,False] and route(bound)=='review'
            failed=probe(window,name,'timeout')
            assert failed['stop']=='llm_error' and route(failed)=='review'
            rows.append(dict(config=name,success=len(hits),history=int(history),
                             rejected_invalid=2+int(not history),timeout_review=1))
    dest=CODE.parent/'09_Thesis/audit/replay_checks.csv'
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=['config','windows','success','history','rejected_invalid','timeout_review'])
        w.writeheader()
        for name in CONFIGS:
            sub=[r for r in rows if r['config']==name]
            w.writerow(dict(config=name,windows=len(sub),**{k:sum(r[k] for r in sub) for k in list(rows[0])[1:]}))
    print(dest.read_text())


if __name__=='__main__':
    run()
