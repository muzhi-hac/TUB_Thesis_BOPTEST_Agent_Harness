import sys
from pathlib import Path
import json
import pandas as pd
import pytest
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'experiments'))
import verify_archive
import snapshot_recheck as recheck


def test_validate_configuration_history(tmp_path):
    family='mlp'
    configs=recheck.w.configs_for(family)
    for i,c in enumerate(configs):
        (tmp_path/f'cfg{i}.json').write_text(json.dumps(dict(id=i,config=c,loss=i+.1)))
    recheck.validate_grid(tmp_path,family,configs[0],.1)
    with pytest.raises(ValueError,match='winner'):
        recheck.validate_grid(tmp_path,family,configs[1],1.1)
    (tmp_path/'cfg7.json').write_text(json.dumps(dict(id=7,config={'hidden':999},loss=7.1)))
    with pytest.raises(ValueError,match='drift'):
        recheck.validate_grid(tmp_path,family,configs[0],.1)


def test_csv_comparison_does_not_mask_value_or_row_changes(tmp_path):
    source=pd.DataFrame({'id':['a','b'],'value':[1.,2.]}).rename_axis(columns='old_axis')
    target=tmp_path/'expected.csv'
    source.to_csv(target,index=False)
    verify_archive.compare(source,target)
    with pytest.raises(AssertionError):
        verify_archive.compare(source.iloc[::-1],target)
    with pytest.raises(AssertionError):
        verify_archive.compare(source.assign(value=0.),target)
    with pytest.raises(ValueError):
        verify_archive.compare(source.rename(columns={'value':'renamed'}),target)
