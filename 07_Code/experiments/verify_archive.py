"""Offline replication of exported aggregate tables. Does not require or inspect 06_Data."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import pandas as pd
from pandas.testing import assert_frame_equal

import dev_tables
from summarize_wp1_dev import summarize
from agent_archive_audit import collect, summarize as summarize_agent, paired_delta
from offline_audit import summary as summarize_detector, citation_controls
from pilot_audit import paired

ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/'07_Code/experiments/results'
V=RESULT/'dev_v2'
AUDIT=ROOT/'09_Thesis/audit'


def compare(frame,path):
    expected=pd.read_csv(path)
    got=frame.reset_index(drop=True).rename_axis(columns=None)
    if set(expected.columns)!=set(got.columns):
        raise ValueError('Mismatched columns: '+path.name)
    assert_frame_equal(expected,got[expected.columns],check_dtype=False,atol=1e-8,rtol=1e-7)
    print(f'{path.name}: {len(got)} rows OK')


def main():
    if not __debug__:
        raise RuntimeError('Run without -O: validation requires enabled assertions')
    raw=pd.read_csv(V/'dev.csv')
    if len(raw)!=60 or raw.bundle.nunique()!=60:
        raise ValueError('Wrong number of model artifacts')
    summary,r3=summarize(raw)
    compare(summary.reset_index(),V/'summary.csv')
    compare(r3,V/'r3.csv')
    with TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        sub=scratch/'dev_v2'
        sub.mkdir()
        for file in ('dev.csv','summary.csv','events.csv','cost_dev.csv'):
            shutil.copyfile(V/file,sub/file)
        shutil.copyfile(RESULT/'wp1_forward_dev.csv',scratch/'wp1_forward_dev.csv')
        old=dev_tables.ROOT,dev_tables.V
        try:
            dev_tables.ROOT,dev_tables.V=scratch,sub
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                dev_tables.build()
        finally:
            dev_tables.ROOT,dev_tables.V=old
        for name in ('weighting','forward_summary','event_summary','by_case','cost_summary'):
            compare(pd.read_csv(sub/(name+'.csv')),V/(name+'.csv'))
    models,influence=paired(pd.read_csv(V/'events.csv'))
    compare(models.reset_index(),AUDIT/'paired.csv')
    compare(influence.reset_index(),AUDIT/'influence.csv')
    traces=collect()
    compare(summarize_agent(traces),AUDIT/'agent_process.csv')
    compare(paired_delta(traces),AUDIT/'agent_paired.csv')
    compare(summarize_detector(),RESULT/'wp3_archive_debug.csv')
    compare(citation_controls().reset_index(),RESULT/'wp2_citation_controls.csv')
    print('13 tables reproduced. No claim of retraining or new inference.')


if __name__=='__main__':
    main()
