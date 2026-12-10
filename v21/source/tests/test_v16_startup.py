import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_startup as S
import numpy as np
import pandas as pd
import torch
import pytest

def data(orig,cohort='train',family='f000'):
    orig=np.tile(orig,2);n=len(orig);rng=np.random.default_rng(31)
    x=rng.normal(size=(n,4,4)).astype('f');s=np.ones((n,5,3),'f');r=np.ones((n,4),'f');y=np.tile(np.arange(1,6,dtype='f'),(n,1));s[-1,-1,0]=0;y[-1,-1]=0
    i=pd.DataFrame(dict(domain='optical',cohort=cohort,family=family,seed=31,case='sham',run_id=np.repeat([family+'a',family+'b'],n//2),origin=orig,band=np.where(orig<8,'20_35ms',np.where(orig<16,'40_75ms','80_225ms'))))
    return x,s,r,y,i

def test_matched_budget():
    late=data(np.arange(16,46));early=data(S.EARLY);d=S.mixed_train(late,early)
    assert len(d[-1])==60 and len(S.MIX)==30 and len(S.LATE)==18 and len(set(S.MIX))==30
    assert all(np.array_equal(g.origin,S.MIX) for _,g in d[-1].groupby('run_id'))
    with pytest.raises(ValueError):S.mixed_train(late,data(S.EARLY,'validation_shift'))
    with pytest.raises(ValueError):S.mixed_train(late,data(np.arange(5,16)))

def test_prior_no_validation_truth():
    tr=S.mixed_train(data(np.arange(16,46)),data(S.EARLY));va=data(np.arange(4,46),'validation_shift','f040');p,t=S.origin_prior(tr,va);va[3][:]=999;q,_=S.origin_prior(tr,va)
    assert np.array_equal(p,q) and p[-1,-1]==0 and len(t)==210
    with pytest.raises(ValueError):S.origin_prior(va,va)

def test_training_and_export(tmp_path):
    torch.set_num_threads(1);tr=S.mixed_train(data(np.arange(16,46)),data(S.EARLY));sel=data(np.arange(16,46),'validation_in_range','f032');va=data(np.arange(4,46),'validation_shift','f040')
    with pytest.raises(ValueError):S.fit(tr,va,2.,True)
    m,c,b=S.fit(tr,sel,2.,True);tp,trees=S.C.tree(tr,va,True);prior,pr=S.origin_prior(tr,va);pred=S.C.baselines(tr,va);pred.update(late_transformer=S.C.predict(m,va),late_histgb=tp,mixed_transformer=S.C.predict(m,va),mixed_histgb=tp,origin_prior=prior)
    full=S.C.ledger(va,pred,4);res=S.summarize(full);assert set(res['point_summary'].band)=={'20_35ms','40_75ms','80_225ms'}
    S.save(tmp_path,dict(role=S.ROLE),True,full,res,c,m,trees,pr,2.,b,{})
    dest=tmp_path/Path(str(S.OUT)+'_smoke');assert S.B.R.verified(dest)['smoke']
    with pytest.raises(FileExistsError):S.save(tmp_path,{},True,full,res,c,m,trees,pr,2.,b,{})
    (dest/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):S.B.R.verified(dest)

def test_archive_replay(tmp_path):
    torch.set_num_threads(1);tr=data(np.arange(16,46));va=data(np.arange(4,46),'validation_shift','f040');m=S.C.HistoryTransformer(2.);tp,trees=S.C.tree(tr,va,True);pred=S.C.baselines(tr,va);pred.update(transformer=S.C.predict(m,va),histgb=tp)
    full=S.C.ledger(va,pred,4);dest=tmp_path/S.C.OUT;dest.mkdir(parents=True);full.to_csv(dest/'predictions.csv',index=False);torch.save(m.state_dict(),dest/'transformer_h4.pt');S.joblib.dump(trees,dest/'histgb_h4.joblib')
    out,replay=S.archived(tmp_path,va,2.);assert max(replay.values())<3e-5 and set(out)=={'late_transformer','late_histgb','persistence','median','median_coldstart'}
    full.loc[0,'actual']=999;full.to_csv(dest/'predictions.csv',index=False)
    with pytest.raises(ValueError):S.archived(tmp_path,va,2.)
