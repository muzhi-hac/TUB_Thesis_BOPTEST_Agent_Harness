from pathlib import Path
import json
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import ablation_dev as a
from agent_archive_audit import trace_stats


def baseline():
    labels=pd.DataFrame(dict(key=['pos','neg'],label=['retain','dismiss'],weight=[.5,.5]))
    rows=pd.DataFrame([dict(key=k,config=cfg,verdict=v,stop='answered',judge='classified',
                        total_tokens=4,agent_tokens=3,total_s=1,tools=1,incomplete_usage=False)
                       for cfg in a.CONFIGS for k,v in [('pos','RETAIN'),('neg','DISMISS')]])
    return rows,labels


def test_full_design_and_baseline():
    rows,labels=baseline()
    s=a.score(rows,labels).set_index('config')
    assert s.loc['detector','strict_weighted_accuracy']==.5
    assert s.loc['detector','reduction']==0
    assert s.loc['H1','strict_weighted_accuracy']==1
    with pytest.raises(ValueError):
        a.score(rows.iloc[1:],labels)


def test_failed_or_ambiguous_answers_do_not_silence_alerts():
    rows,labels=baseline()
    rows.loc[rows.key=='neg','judge']='judge_error'
    rows.loc[rows.key=='pos','verdict']='REVIEW'
    s=a.score(rows,labels).set_index('config').loc['vanilla']
    assert s.strict_weighted_accuracy==0 and s.retention==1 and s.reduction==0 and s.reviews==2


def test_judge_sees_only_prose():
    def post(_,payload,timeout):
        assert json.loads(payload['input'][0]['content'])=={'answer':'test prose'}
        return {'output':[{'type':'message','content':[{'type':'output_text','text':'RETAIN or DISMISS'}]}]}
    assert a.classify('test prose',post)==('REVIEW','invalid_judge')


def test_listing_signals_is_not_reading_them():
    log=dict(type='tool',name='get_hvac_signals',ok=True,args={},output={'available_signals':['x']})
    r=trace_stats(dict(log=[log,log],final=''))
    assert r['missing_hvac'] and r['repeated_calls']==1


def test_budget_denies_retry_after_401(tmp_path,monkeypatch):
    transport=a.Relay(tmp_path,'nonsecret-fixture')
    transport.deadline=float('inf')
    calls=[]
    class Response:
        status_code=401
        def __enter__(self):return self
        def __exit__(self,*args):pass
    def post(*args,**kwargs):
        calls.append(1)
        return Response()
    monkeypatch.setattr(transport.session,'post',post)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            transport('/responses',dict(model=a.MODEL),timeout=1)
    assert len(calls)==1 and transport.fatal
    assert 'nonsecret-fixture' not in (tmp_path/'slot-001.json').read_text()
