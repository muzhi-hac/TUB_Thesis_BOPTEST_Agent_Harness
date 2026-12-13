"""Paired BOPTEST pilots on development cycles only. Resume from checked raw twins."""
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from reproduce_check import CASES, REPO, payload, compute_loads

OUT = REPO/'06_Data'/'paired_dev'
URL = 'http://127.0.0.1:8000'
# cycle, controls, constant or offset, value
PLAN = {
    'R1': (0, ['oveTSet'], 'offset', 2.),
    'R2': (1, ['oveHeaPumY'], 'fixed', 1.),
    'R3': (11, ['oveHeaPumY'], 'fixed', 0.),
    'R4': (10, ['oveTSet'], 'fixed', 294.35),
    'O1': (0, ['hvac_oveZonActCor_yReaHea'], 'fixed', 1.),
    'O2': (1, ['hvac_oveAhu_yOA'], 'fixed', 1.),
    'O3': (11, ['hvac_oveZonSup'+z+'_TZonHeaSet' for z in ('Cor','Eas','Nor','Sou','Wes')], 'fixed', 293.15),
    'O4': (6, ['hvac_oveAhu_TSupSet'], 'offset', 3.)
}


def commands(fid, normal, h):
    _, points, mode, value = PLAN[fid]
    result = {}
    for p in points:
        active = normal is not None and h < 72
        result[p+'_activate'] = int(active)
        if active:
            result[p+'_u'] = value + (float(normal[p+'_u'].iloc[h]) if mode == 'offset' else 0)
    return result


def simulate(session, case, fid, start, normal):
    tid = payload(session.post(URL+'/testcases/'+case+'/select',timeout=600))['testid']
    def api(method, path, body=None):
        return payload(session.request(method, URL+'/'+path+'/'+tid, json=body, timeout=900))
    try:
        spec = api('GET','inputs')
        api('PUT','scenario',{'electricity_price':'constant'})
        api('PUT','step',{'step':3600})
        api('PUT','initialize',{'start_time':start,'warmup_period':604800})
        rows=[]
        for h in range(96):
            cmd=commands(fid,normal,h)
            for k,v in cmd.items():
                if k not in spec or not np.isfinite(v):
                    raise ValueError(k)
                lo,hi=spec[k].get('Minimum'),spec[k].get('Maximum')
                if (lo is not None and v<float(lo)) or (hi is not None and v>float(hi)):
                    raise ValueError((k,v,lo,hi))
            rows.append(api('POST','advance',cmd))
        return pd.DataFrame(rows)
    finally:
        session.put(URL+'/stop/'+tid,timeout=60).raise_for_status()


def check(fid, start, a, b):
    for trajectory, reference in ((a,None),(b,a)):
        if not np.array_equal(trajectory.time,start+np.arange(1,97)*3600):
            raise ValueError('clock')
        for h in range(96):
            for k,v in commands(fid,reference,h).items():
                if not np.isclose(trajectory[k].iat[h], v, atol=.0001,rtol=0):
                    raise ValueError((h,k,v,trajectory[k].iat[h]))
    weather=[k for k in a if k.startswith('weaSta_')]
    if not weather or not np.allclose(a[weather],b[weather],atol=1e-5,rtol=1e-6):
        raise ValueError('weather mismatch')


def validate_reuse(directory, cfg):
    summary=json.loads((directory/'summary.json').read_text())
    required={name:cfg[name] for name in ('version','start_s','warmup_s','step_s','split','recovery_h')}
    required.update(case='R3',fault_h=cfg['override_h'])
    if cfg['id']!='R3' or any(summary.get(k)!=v for k,v in required.items()):
        raise ValueError("Incompatible R3 pilot summary")
    a,b=[pd.read_csv(directory/f'{arm}.csv') for arm in ('normal','fault')]
    check('R3',cfg['start_s'],a,b)


def pilot(session, fid, version, reuse_r3=None):
    cycle, points, mode, value = PLAN[fid]
    start=(365+28*cycle+14)*86400
    case,folder = CASES['residential' if fid.startswith('R') else 'office']
    path = OUT/fid
    path.mkdir(exist_ok=True, parents=True)
    cfg = dict(id=fid,case=case,version=version,cycle=cycle,start_s=start,step_s=3600,
               warmup_s=604800,override_h=72,recovery_h=24,points=points,mode=mode,value=value,split='val')
    if fid=='R3' and reuse_r3 is not None:
        validate_reuse(reuse_r3,cfg)
    meta=path/'protocol.json'
    if meta.exists() and json.loads(meta.read_text())!=cfg:
        raise ValueError('Changed protocol')
    meta.write_text(json.dumps(cfg,indent=2))
    normal=None
    for tag in ('normal','fault'):
        f=path/(tag+'.csv')
        if fid=='R3' and reuse_r3 is not None:
            content=(reuse_r3/f.name).read_bytes()
            if f.exists() and f.read_bytes()!=content:
                raise ValueError('Refusing to mix cached and supplied R3 trajectories')
            if not f.exists():
                f.with_suffix('.part').write_bytes(content)
                f.with_suffix('.part').replace(f)
        elif not f.exists():
            print(fid,tag,'starting',flush=True)
            data=simulate(session,case,fid,start,normal)
            data.to_csv(f.with_suffix('.part'),index=False)
            f.with_suffix('.part').replace(f)
        cfg[tag+'_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
        if tag=='normal':
            normal=pd.read_csv(f)
        else:
            fault=pd.read_csv(f)
    check(fid,start,normal,fault)
    info=json.loads((REPO/'06_Data'/folder/'knowledge.json').read_text())
    loads=[compute_loads(x,info) for x in (normal,fault)]
    if not all(np.isfinite(x).all().all() for x in loads):
        raise ValueError('invalid power')
    out=pd.DataFrame({'time':normal.time})
    for load in loads[0]:
        for tag,frame in zip(('normal','fault'),loads):
            out[tag+'_'+load]=frame[load]
        diff=loads[1][load]-loads[0][load]
        cfg[load]=dict(normal_kwh=float(loads[0][load][:72].sum()),delta_kwh=float(diff[:72].sum()),
                       recovery_delta_kwh=float(diff[72:].sum()))
    out.to_csv(path/'loads.csv',index=False)
    (path/'checked.json').write_text(json.dumps(cfg,indent=2))
    print('checked',fid,cfg['cooling_kw' if fid=='O4' else 'heating_kw'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-r3',type=Path,help='Optional existing R3 pilot with matching summary and both CSVs')
    args=parser.parse_args()
    with requests.Session() as session:
        session.trust_env=False
        version=payload(session.get(URL+'/version',timeout=10))
        errors=[]
        for fid in ('R3','R1','R2','R4','O1','O2','O3','O4'):
            try:
                pilot(session,fid,version,args.reuse_r3)
            except Exception as exc:
                print('ERROR',fid,repr(exc),flush=True)
                errors.append(fid)
        if errors:
            raise SystemExit('Review '+str(errors))
