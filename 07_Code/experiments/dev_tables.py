"""Build auditable development-only summary tables from local copies of WSL result CSVs."""
import pandas as pd
import numpy as np
from pathlib import Path
from summarize_wp1_dev import summarize

ROOT=Path(__file__).resolve().parent/'results'
V=ROOT/'dev_v2'


def build():
    models=pd.read_csv(V/'dev.csv')
    summary,r3=summarize(models)
    assert models.bundle.nunique()==60
    check=pd.read_csv(V/'summary.csv',index_col=0)
    np.testing.assert_allclose(check.loc[summary.index,'skill'],summary.skill)
    cells=models.groupby(['model','building']).skill.mean().unstack()
    cells['equal_buildings']=cells.mean(axis=1)
    cells['equal_loads']=summary.skill
    cells.to_csv(V/'weighting.csv')
    check_forward=pd.read_csv(ROOT/'wp1_forward_dev.csv')
    assert len(check_forward)==60 and (check_forward.naive>0).all()
    check_forward['skill']=1-check_forward.pinball/check_forward.naive
    forward=check_forward.pivot_table(index='model',columns='group',values='skill')
    forward.to_csv(V/'forward_summary.csv')
    print(cells.round(4).to_string())
    if not (V/'events.csv').exists():
        return
    d=pd.read_csv(V/'events.csv')
    assert len(d)==384 and not d.duplicated(['case','seed','model','rule','arm']).any()
    assert set(d.case)=={c+str(n) for c in 'OR' for n in (1,2,3,4)}
    grouped=d.groupby(['rule','model','arm'])[['active_alarm','within_24','recovery_only']].sum()
    grouped.to_csv(V/'event_summary.csv')
    paired=d.query('rule=="tuned" and arm=="fault"')
    percase=paired.groupby('case')[['diff_kwh','recovery_kwh']].first()
    for fam in ['lightgbm','mlp','lstm','linear_qr']:
        a=paired[paired.model==fam].sort_values(['case','seed'])
        percase[fam]=a.groupby('case').first_h.agg(lambda x:'/'.join(str(int(v)) if pd.notna(v) else '-' for v in x))
    percase.to_csv(V/'by_case.csv')
    print(grouped.to_string())
    print(percase.to_string())
    if (V/'cost_dev.csv').exists():
        cost=pd.read_csv(V/'cost_dev.csv')
        assert len(cost)==20 and not cost.duplicated(['model','building','load']).any()
        costs=cost.groupby('model')[['fit_s','infer_ms_24','shap_s_24','peak_process_mb']].median()
        costs.to_csv(V/'cost_summary.csv')
        print(costs.round(4).to_string())


if __name__=='__main__':
    build()
