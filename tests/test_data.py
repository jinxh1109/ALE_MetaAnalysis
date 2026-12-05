from pathlib import Path
import pytest
from ale_pipeline.data import load_table,select,payload,summary
ROOT=Path(__file__).resolve().parents[1]
def test_demo():
    df=load_table(ROOT/'data/example_synthetic.csv')
    assert len(select(df,'BM_all'))==3
    assert len(payload(select(df,'BM_static')))==1
    assert summary(df,['BM_all']).independent_samples.iloc[0]==2
def test_empty(tmp_path):
    source = ROOT / 'data/example_synthetic.csv'
    empty = tmp_path / 'coordinates.csv'
    empty.write_text(source.read_text(encoding='utf-8').splitlines()[0] + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Empty'):
        load_table(empty)
def test_overlap_merge():
    df=load_table(ROOT/'data/example_synthetic.csv')
    df.loc[df.index[-1],'Sample_ID']='S1'
    df.loc[df.index[-1],'N']=24
    assert len(payload(df))==1
