from pathlib import Path
import sys
import io
import json
import pytest
import pandas as pd
root = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'boptest')]
from dev_pairs import commands
from llm_client import read_stream
from fidelity import check_citations
from harness import check_triage,check_h1,parse_verdict


def test_offset_release_and_supervisory_points():
    base=pd.DataFrame({'oveTSet_u':[291.15]*96})
    assert commands('R1',base,0)['oveTSet_u']==293.15
    assert commands('R1',base,72)=={'oveTSet_activate':0}
    assert len(commands('O3',base,71))==10
    assert all(v==0 for v in commands('O3',None,1).values())


def test_stream_requires_terminal():
    event=dict(type='response.completed',response={'output':[1]})
    assert read_stream(io.BytesIO(b'data: '+json.dumps(event).encode()+b'\n'))=={'output':[1]}
    for data in [b'data: [DONE]\n',b'data: {"type":"response.incomplete"}\n']:
        with pytest.raises(RuntimeError):
            read_stream(io.BytesIO(data))


def test_grounding_not_just_number_pool():
    bundle={'load':'heat','unit':'kW','hourly':[dict(time='t',observed=2,p50=3,p10=1,p90=4,z=-.33)]}
    claim=dict(id='H000.observed',variable='heat.observed',time='t',unit='kW',value=2,vs_p50='below')
    assert check_citations(bundle,[claim])['precision']==1
    for key,value in [('id','bad'),('variable','heat.p50'),('value',3),('unit','K'),('time','next'),('vs_p50','above')]:
        assert check_citations(bundle,[dict(claim,**{key:value})])['precision']==0
    assert check_citations(bundle,[])['precision'] is None


def test_triage_requires_measurements_not_tool_names():
    log=[dict(type='tool',name=s,ok=True,output={}) for s in ('predict_load','detect_anomalies','get_hvac_signals')]
    assert 'HVAC' in check_triage('Verdict: possible equipment or control problem',log)
    assert parse_verdict('Verdict: insufficient evidence')=='insufficient evidence'
    assert parse_verdict('Verdict: no anomaly or possible equipment or control problem') is None
    assert check_h1('The valve is stuck',[dict(type='tool',name='get_model_track_record',ok=False)])


def test_cited_answer_needs_both_linked_ids():
    from fidelity import cited_answer
    bundle={'load':'heat','unit':'kW','hourly':[dict(time='t',observed=2,p50=3,p10=1,p90=4,z=-.33)]}
    claim=dict(id='H000.observed',variable='heat.observed',time='t',unit='kW',value=2,vs_p50='below')
    resp=dict(explanation='H000.observed below H000.p50',citations=[claim])
    assert cited_answer(bundle,resp)['reference_coverage']==.5
    resp['citations'].append(dict(id='H000.p50',variable='heat.p50',time='t',unit='kW',value=3))
    assert cited_answer(bundle,resp)['matched_observed_median']


def test_signal_history_never_contains_window():
    import numpy as np
    from evidence import hvac_signal_changes
    frame = pd.DataFrame({'temp':np.r_[np.zeros(168),np.ones(72)]})
    row=hvac_signal_changes(frame,np.arange(168,240),['temp'],{})[0]
    assert row['previous_week_same_hours_mean']==0 and row['window_mean']==1
