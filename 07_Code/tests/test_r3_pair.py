import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "boptest"))
import run_r3_pair as r


def test_r3_command():
    assert r.command(71, True) == {"oveHeaPumY_activate": 1, "oveHeaPumY_u": 0}
    assert r.command(72, True) == r.command(0, False) == {"oveHeaPumY_activate": 0}


def test_r3_pair_checks():
    normal = pd.DataFrame({"time": r.START + 3600 * np.arange(1, 97),
                           r.HEAT: 1000., "oveHeaPumY_activate": 0,
                           "oveHeaPumY_u": 0.5, "weaSta_reaWeaTDryBul_y": 275.})
    fault = normal.copy()
    fault.loc[:71, ["oveHeaPumY_u", r.HEAT]] = 0
    fault.loc[:71, "oveHeaPumY_activate"] = 1
    assert r.compare(normal, fault)["fault_delta_kwh_hourly_estimate"] == -72
    with pytest.raises(ValueError, match="timestamps"):
        r.compare(normal, fault.iloc[:-1])
    fault.loc[72, "oveHeaPumY_activate"] = 1
    with pytest.raises(ValueError, match="release"):
        r.compare(normal, fault)


def test_reuse_rejects_wrong_split_and_unmatched_clocks(tmp_path):
    import dev_pairs as dp
    import json
    cfg=dict(id='R3',version={'version':'1.0.0-dev'},start_s=r.START,warmup_s=r.WARMUP,
             step_s=3600,split='val',recovery_h=24,override_h=72)
    summary=dict(cfg,case='R3',fault_h=72)
    for arm in ('normal','fault'):
        frame=pd.DataFrame(dict(time=r.START+np.arange(1,97)*3600,weaSta_reaWeaTDryBul_y=275.,
                                oveHeaPumY_activate=(np.arange(96)<72)&(arm=='fault'),oveHeaPumY_u=0.))
        frame.to_csv(tmp_path/(arm+'.csv'),index=False)
    meta=tmp_path/'summary.json'
    meta.write_text(json.dumps(summary))
    dp.validate_reuse(tmp_path,cfg)
    meta.write_text(json.dumps(dict(summary,split='test')))
    with pytest.raises(ValueError,match='summary'):
        dp.validate_reuse(tmp_path,cfg)
    meta.write_text(json.dumps(summary))
    frame.iloc[:-1].to_csv(tmp_path/'fault.csv',index=False)
    with pytest.raises(ValueError,match='clock'):
        dp.validate_reuse(tmp_path,cfg)
