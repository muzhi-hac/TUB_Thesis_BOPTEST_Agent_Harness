import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import relay_physical as run


def patch(monkeypatch,tmp_path):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'get_key',lambda:'fake-credential')
    monkeypatch.setattr(run,'plan',lambda:{r:({},dict(seq=i)) for i,r in enumerate(run.ORDER)})
    monkeypatch.setattr(sys,'argv',['relay_physical.py','--live'])


def test_resume_never_exceeds_six(monkeypatch,tmp_path):
    patch(monkeypatch,tmp_path)
    calls=[]
    def fake(session,key,payload):
        calls.append(payload)
        return dict(prompt_hash=run.digest(payload),finish='stop',model='fixture',seconds=1,text='{}')
    monkeypatch.setattr(run,'request_one',fake)
    run.main()
    run.main()
    assert len(calls)==6
    assert len(list(tmp_path.glob('*.answer.json')))==6
    assert not any('fake-credential' in p.read_text() for p in tmp_path.iterdir())


def test_error_stops_without_retry(monkeypatch,tmp_path):
    patch(monkeypatch,tmp_path)
    def fail(*args):
        raise RuntimeError('HTTP 401')
    monkeypatch.setattr(run,'request_one',fail)
    run.main()
    assert len(list(tmp_path.glob('*.attempt')))==1
    assert not list(tmp_path.glob('*.answer.json'))
