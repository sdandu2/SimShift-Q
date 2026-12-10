import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import review_v16_graph_policies as R
import numpy as np
import pandas as pd
import pytest

def test_guard():
    assert np.array_equal(R.guard([5,6,7],[0,1,2],['0_to_1','gt1_to_5','gt5']),[0,6,7])
    with pytest.raises(ValueError):R.guard([1],[0],['unknown'])

def test_threshold_ties():
    p=[.9,.8,.8,.1];y=[True,True,False,False]
    assert R.select_threshold(p,y,0)==.9
    assert R.select_threshold(p,y,.5)==.8

def test_no_alert():
    assert R.select_threshold([.9,.1],[False,True],0)>1

def test_paired():
    a=R.paired([1,1,1]);assert a['ci_low']==a['ci_high']==1 and a['wins']==3

def test_alignment():
    rows=[]
    for m in R.MODELS:
        rows.append(dict(training_seed=31,cohort='validation_in_range',topology='chain3',physical_id='p',family='f',run_id='r',origin=16,step=1,phase='pre',history_band='0_to_1',actual=1.,active=True,model=m,predicted=0.))
    d=pd.DataFrame(rows);w=R.wide_points(d,False);assert w.graph_transformer_guarded.iloc[0]==0
    with pytest.raises(ValueError):R.wide_points(pd.concat([d,d.iloc[:1]]),False)
    with pytest.raises(ValueError):R.wide_points(d.iloc[:-1],False)
    d.loc[0,'history_band']='gt5'
    with pytest.raises(ValueError):R.wide_points(d,False)
