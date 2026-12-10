from pathlib import Path
from collections import Counter
import sys,copy
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v17_confirmation_dataset as R
from test_v16_topology_dataset import fixture
ROOT=Path(__file__).resolve().parents[1]

def test_design_independence():
    fs=R.families();R.validate_design(fs,R.D.families());R.validate_design(R.families(True),R.D.families(),True)
    assert len(fs)==104 and len({R.physical(f) for f in fs})==44
    assert Counter(f['topology'] for f in fs if f['cohort']==R.PRIMARY)=={n:20 for n in R.NOVEL}
    assert Counter(f['coherence_s'] for f in fs if f['cohort']==R.PRIMARY)=={v:20 for v in (.015,.03,.06,.07)}
    assert min(s for f in fs for s in f['seeds'])>=200000
    assert min(b-a for a,b in zip(sorted(s for f in fs for s in f['seeds']),sorted(s for f in fs for s in f['seeds'])[1:]))>=20
    bad=copy.deepcopy(fs);bad[0]['seeds'][0]=R.D.families()[0]['seeds'][0]
    with pytest.raises(ValueError):R.validate_design(bad,R.D.families())

def test_plan_and_new_graphs():
    p=R.make_plan(ROOT,{'role':R.ROLE});assert len(p['configs'])==1248 and len(R.make_plan(ROOT,{'role':R.ROLE},True)['configs'])==84
    assert R.GRAPHS['branch5'].path()==(1,2,3,4);assert R.GRAPHS['chorded_ring5'].path()==(1,2,4)
    assert all(f['end_ms']+50<=230 for f in p['families'])
    assert p['no_refit'] and p['no_threshold_retuning'] and p['primary_physical_groups']==20
    import run_v16_graph_forecast as E
    for name in R.NOVEL:
        f=next(f for f in p['families'] if f['topology']==name);g=R.GRAPHS[name];c=R.config(ROOT,f,f['seeds'][0],'sham');t,_=fixture(c,g,R.Fault(f['start_ms'],f['end_ms'],0))
        x,a,m,h,s,y=E.windows(t,c,g);assert x.shape==(30,16,5,9) and m.all()

def test_resume_corruption(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[2]
    R.generate_family(ROOT,d,f,'abc',fixture);target=d/'families'/f['family'];R.check_family(target,f,'abc')
    R.generate_family(ROOT,d,f,'abc',lambda *a:pytest.fail('must resume'))
    (target/'metrics.csv').write_text('corrupt')
    with pytest.raises(ValueError):R.generate_family(ROOT,d,f,'abc',fixture)

def test_smoke_and_plan_seal(tmp_path,monkeypatch):
    (tmp_path/'configs').mkdir();(tmp_path/'configs/pilot.yaml').write_bytes((ROOT/'configs/pilot.yaml').read_bytes())
    monkeypatch.setattr(R,'audit',lambda root:{'role':R.ROLE})
    with pytest.raises(FileNotFoundError):R.generate(tmp_path,True,runner=fixture)
    R.seal(tmp_path);d,p,h=R.load_plan(tmp_path)
    with pytest.raises(FileNotFoundError):R.generate(tmp_path,False,1,fixture)
    R.generate(tmp_path,True,runner=fixture);sd,sp,sh=R.load_plan(tmp_path,True);assert R.verify_complete(sd,sp,sh)['runs']==84
    assert 'mean_pairs' not in (sd/'REPORT.md').read_text()
    R.generate(tmp_path,False,1,fixture);assert len(list((d/'families').iterdir()))==1 and not (d/'complete.json').exists()
    with pytest.raises(FileExistsError):R.seal(tmp_path)
    (sd/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):R.verify_complete(sd,sp,sh)
    (d/'plan.json').write_text('{}')
    with pytest.raises(ValueError):R.load_plan(tmp_path)

def test_zero_and_rejected_retention(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[0]
    def reject(c,g,iv):
        t,m=fixture(c,g,iv);t['new_delivered_pairs']=0;t['cumulative_delivered_pairs']=0;t['request_approved_so_far']=False;m.update(total_delivered_pairs=0,request_approved=False);return t,m
    R.generate_family(ROOT,d,f,'abc',reject);p=d/'families'/f['family'];R.check_family(p,f,'abc');v=pd.read_csv(p/'metrics.csv');assert len(v)==36 and not v.request_approved.any() and v.zero_bin_fraction.eq(1).all()

def test_bad_prefix(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[0]
    def bad(c,g,iv):
        t,m=fixture(c,g,iv)
        if iv.extra_db:t.loc[0,'r1_raw_memories']-=1;t.loc[0,'r1_occupied_memories']+=1;t.loc[0,'r1_nonraw_fraction']=1/c['simulation']['memory_sizes']['r1']
        return t,m
    with pytest.raises(AssertionError):R.generate_family(ROOT,d,f,'abc',bad)
    assert not list((d/'families').iterdir())
