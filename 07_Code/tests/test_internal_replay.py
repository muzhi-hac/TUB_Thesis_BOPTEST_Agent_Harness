from pathlib import Path
import csv
import hashlib
import json
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from pilot_ratings import DIM,validate,quadratic_kappa,create
from window_replay import Window,probe,route,CONFIGS


def test_scripted_dispatch(tmp_path):
    evidence={'knowledge':{},'hvac_signals':[],'tools':{'history':{},'shap':{},
        'detector':{'events':[{'start':'A','end':'B'}]},
        'predictions':{'load':'heat','hourly':[{'time':'A'},{'time':'B'}]}}}
    raw=json.dumps(evidence).encode()
    file=tmp_path/(hashlib.sha256(raw).hexdigest()[:20]+'.json')
    file.write_bytes(raw)
    box=Window(file)
    for name in CONFIGS:
        result=probe(box,name)
        assert result['stop']=='answered' and route(result)=='review'
        assert result['n_tool_calls']==5+int('H1' in name)
        assert route(probe(box,name,'timeout'))=='review'
        assert [x['ok'] for x in probe(box,name,'bounds')['log'] if x['type']=='tool']==['H1' in name,False,False]
    file.write_bytes(raw+b' ')
    with pytest.raises(ValueError):
        Window(file)


def test_rating_inputs(tmp_path):
    (tmp_path/'private_map.csv').write_text('rater,item,slot,case,condition\nA,abc,1,R3,B\n')
    answers={'abc_'+d:'4' for d in DIM}
    assert validate(tmp_path,'A',answers)[1]['domain' if 'domain' in DIM else DIM[0]]==4
    with pytest.raises(ValueError):
        validate(tmp_path,'B',answers)
    for value in ['0','6','2.5','',None,True]:
        with pytest.raises(ValueError):
            validate(tmp_path,'A',dict(answers,abc_grounding=value))


def test_kappa():
    assert quadratic_kappa([1,2,5],[1,2,5])==1
    assert quadratic_kappa([1,5],[5,1])==-1
    assert quadratic_kappa([4,4],[4,4]) is None
    with pytest.raises(ValueError):
        quadratic_kappa([],[])
