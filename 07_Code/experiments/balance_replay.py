"""Generate a blinded replay index; retain every eligible window, use stratum weights."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'06_Data/wp3_dev/matched_dev_v1'


def weight(rows):
    strata=['building','load','k','d','g']
    tab=rows.loc[rows.eligible].copy()
    if not tab.key.is_unique or tab.key.isna().any() or tab[strata].isna().any().any():
        raise ValueError('Invalid keys or strata')
    counts=tab.groupby(strata+['label']).size().unstack(fill_value=0)
    if set(counts.columns)!={'retain','dismiss'} or (counts==0).any().any():
        raise ValueError('Each stratum requires both outcomes')
    tab['weight']=.5/len(counts)/tab.groupby(strata+['label']).key.transform('size')
    return tab


def main():
    table=weight(pd.read_csv(BASE/'private_candidates.csv'))
    for r in table.itertuples():
        f=BASE/'inputs'/(r.key+'.json')
        assert hashlib.sha256(f.read_bytes()).hexdigest()[:20]==r.key
        obj=json.loads(f.read_text())
        tools=obj['tools']
        det=tools['detector']
        seq=tools['predictions']['hourly']
        assert len(seq)==r.d and det['load']==r.load==tools['predictions']['load']
        assert (r.k,r.d,r.g)==tuple(det['rule'][x] for x in ('k','d','g'))
        assert len(det['events'])==1 and det['events'][0]['end']==seq[-1]['time']
        assert det['events'][0]['start']==seq[0]['time']
        if r.label=='retain':
            assert r.intervention_h<=72 and pd.isna(r.twin_h)
        else:
            assert r.source.startswith('fp')
    table=table.sample(frac=1,random_state=42)
    table[['key']].to_csv(BASE/'queue.csv',index=False)
    table.to_csv(BASE/'private_scoring.csv',index=False)
    correct=table.label.eq('retain')==table.load.eq('heating_kw')
    score=table.weight[correct].sum()
    assert np.isclose(score,.5) and np.isclose(table.weight.sum(),1)
    out=table.groupby(['building','load','k','d','g','label']).agg(windows=('key','size'),mass=('weight','sum'))
    out.to_csv(ROOT/'09_Thesis/audit/strata.csv')
    print(out.to_string())
    print('Load heuristic: raw',correct.sum(),'/',len(table),'weighted',score)


if __name__=='__main__':
    main()
