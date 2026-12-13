"""Audit development exports, keeping clean false alarms separate from fault matching."""
import json
import sys
import pandas as pd
import numpy as np


def summarize(df):
    keys = ['model', 'building', 'load', 'seed']
    assert len(df) == 60 and not df.duplicated(keys).any()
    assert (df.groupby(keys[:-1]).seed.nunique() == 3).all()
    assert (df.det_n == 1872).all() and (df.forecast_n == 1872).all()
    assert df.loc[df.n_faults > 0, 'f1'].notna().all()
    assert np.allclose(df.skill, 1 - df.forecast_pinball_mean / df.naive_pinball_mean)
    cols = ['skill','clean_fa_day','f1','raw_cov_active','det_cov_active','forecast_cov_active',
            'raw_width_active','det_width_active','det_interval_score_80','raw_interval_score_80']
    cells = df.groupby(keys[:-1])[cols].mean()
    summary = cells.groupby('model').mean().rename(columns={'clean_fa_day':'clean_mean'})
    summary['clean_worst'] = cells.clean_fa_day.groupby('model').max()
    summary['eligible'] = summary.clean_worst <= .1
    summary['seed_sd'] = df.groupby(['model','seed']).skill.mean().groupby('model').std()
    sub = summary[summary.eligible].sort_values('skill', ascending=False)
    close = sub[sub.skill > sub.skill.max() - .01]
    summary['provisional'] = False
    if len(close):
        summary.loc[close.f1.fillna(0).idxmax(), 'provisional'] = True
    r3 = df[df.r3_fault.notna()].sort_values(['model','seed'])
    assert len(r3) == 12
    for r in r3.itertuples():
        events = json.loads(r.r3_fault)
        first = next((s+r.d for s,e in events if s+r.d <= 72), np.nan)
        assert np.isclose(first, r.r3_first_h, equal_nan=True)
    return summary, r3[['model','seed','k','d','g','r3_normal','r3_fault','r3_first_h']]


if __name__ == '__main__':
    summary, r3 = summarize(pd.read_csv(sys.argv[1]))
    for table, suffix in [(summary.reset_index(),'summary'), (r3,'r3')]:
        print(table.round(4).to_string(index=False))
        table.to_csv(sys.argv[1].removesuffix('.csv') + '_' + suffix + '.csv', index=False)
