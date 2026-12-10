from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_graph_forecast as R
from test_v16_topology_dataset import fixture
ROOT=Path(__file__).resolve().parents[1]

def sample(f,case='sham',origins=(16,17,21,25,30,40,45)):
    g=R.D.GRAPHS[f['topology']];seed=f['seeds'][0];c=R.D.config(ROOT,f,seed,case);iv=R.D.Fault(f['start_ms'],f['end_ms'],R.D.CASES[case]);t,m=fixture(c,g,iv);v=R.windows(t,c,g,origins)
    rows=[dict(family=f['family'],physical_id=f['physical_id'],cohort=f['cohort'],topology=f['topology'],run_id=m['run_id'],seed=seed,case=case,origin=o,phase='fixture') for o in origins]
    return v+(pd.DataFrame(rows),)

def join(ds):return tuple(np.concatenate([d[k] for d in ds]) for k in range(6))+(pd.concat([d[-1] for d in ds],ignore_index=True),)

def test_causal_window():
    f=R.D.families()[0];g=R.D.GRAPHS[f['topology']];c=R.D.config(ROOT,f,f['seeds'][0],'sham');t,_=fixture(c,g,R.D.Fault(f['start_ms'],f['end_ms'],0));a=R.windows(t,c,g,[16]);b=t.copy();b.loc[16,'new_delivered_pairs']+=1;b['cumulative_delivered_pairs']=b.new_delivered_pairs.cumsum();b.loc[16:,'request_approved_so_far']=False;b=R.windows(b,c,g,[16]);assert all(np.array_equal(x,y) for x,y in zip(a[:5],b[:5]));assert not np.array_equal(a[5],b[5]);assert a[0].shape==(1,16,5,9)

def test_graph_vs_control_and_parameters():
    d=sample(R.D.families()[0]);x,a,m,h,s,y=R.tensors(d);g=R.GraphTemporal(True);c=R.GraphTemporal(False);assert sum(p.numel() for p in g.parameters())==sum(p.numel() for p in c.parameters());c.load_state_dict(g.state_dict());g.eval();c.eval();assert not torch.equal(R.mixing(a,m,True),R.mixing(a,m,False));o=g(x,a,m,h,s);p=c(x,a,m,h,s);assert not torch.equal(o[0],p[0]);p=c(x,torch.zeros_like(a),m,h,s);assert torch.equal(p[0],c(x,a,m,h,s)[0])

def test_permutation_padding_and_quantile_order():
    d=sample(R.D.families()[0]);x,a,m,h,s,y=R.tensors(d);p=torch.tensor([3,2,0,4,1]);model=R.GraphTemporal(True).eval()
    with torch.inference_mode():
        out=model(x,a,m,h,s);perm=model(x[:,:,p],a[:,p][:,:,p],m[:,p],h,s);xp=x.clone();xp[:,:,3:]=100;pad=model(xp,a,m,h,s)
    for a,b,c in zip(out,perm,pad):assert torch.allclose(a,b,atol=1e-5);assert torch.allclose(a,c,atol=1e-5)
    R.validate(out[0].numpy(),out[1].numpy(),out[2].sigmoid().numpy(),d)

def test_physical_split():
    fs=R.D.families();a=sample(fs[0]);b=sample(fs[24]);R.check_split(a,b);b[-1]['physical_id']=a[-1].physical_id.iloc[0]
    with pytest.raises(ValueError):R.check_split(a,b)

def test_grouped_bootstrap():
    rows=[]
    for pid,fam,topo,err in [('p1','f1','chain5',1),('p1','f2','ring5',3),('p2','f3','chain5',6)]:
        for model,v in [('ref',err),('new',0)]:rows.append(dict(cohort='validation_topology_shift',topology=topo,physical_id=pid,family=fam,run_id=fam,model=model,ae=v))
    s,p=R.summarize(pd.DataFrame(rows),['ae'],'ref',['new']);row=p[p.topology.eq('all')].iloc[0];assert row.physical_groups==2 and row.gain==4

def test_fixture_training_archive(tmp_path):
    torch.set_num_threads(2);fs=R.D.families();d=join([sample(fs[i],case,origins=(16,20,24,28,32,40,45)) for i in (0,8,16,24,28,36,48,56) for case in ('sham','severe_20db')]);res=R.evaluate(d,True);tables,models,curves,epochs,trees,prevalence=res
    assert tables['point_all_summary'].model.nunique()==8;assert tables['risk_pooled'].model.nunique()==4;assert len(curves['graph_transformer'])==2
    meta={'role':R.ROLE};R.save(tmp_path,meta,True,res,recheck=False);dest=R.output(tmp_path,True);R.verify_archive(dest,meta,True)
    checkpoint=torch.load(dest/'graph_transformer.pt',weights_only=True);restored=R.GraphTemporal(checkpoint['graph']);restored.load_state_dict(checkpoint['state_dict']);v=R.subset(d,d[-1].cohort.ne('train'));assert np.array_equal(R.predict(restored,v)[0],R.predict(models['graph_transformer'],v)[0]);(dest/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):R.verify_archive(dest,meta,True)
