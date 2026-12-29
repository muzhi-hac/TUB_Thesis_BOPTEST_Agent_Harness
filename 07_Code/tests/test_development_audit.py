import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
code=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(code/'experiments'))
from pilot_audit import paired
from balance_replay import weight


def test_reject_missing_duplicate_and_wrong_delay():
    d=pd.read_csv(code/'experiments/results/dev_v2/events.csv')
    a,b=paired(d)
    assert b.gap.sum()==4
    assert (a.fault==a.both+a.fault_only).all()
    for bad in [d.iloc[1:],pd.concat([d.iloc[1:],d.iloc[1:2]]),d.assign(within_24=True)]:
        with pytest.raises(ValueError):
            paired(bad)


def test_equal_mass_even_with_uneven_counts():
    d=pd.DataFrame(dict(key=list('abcde'),label=['retain','dismiss','retain','retain','dismiss'],
                        building=['a','a','b','b','b'],load='L',k=3,d=2,g=0,eligible=True))
    w=weight(d)
    assert np.allclose(w.groupby(['building','label']).weight.sum(),.25)
    with pytest.raises(ValueError):
        weight(d.iloc[:-1])
