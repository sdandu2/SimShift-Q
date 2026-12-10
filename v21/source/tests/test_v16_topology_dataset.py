from pathlib import Path
import sys,copy
from collections import Counter
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_topology_dataset as R
from test_v16_topology_pilot import fixture as base_fixture
ROOT=Path(__file__).resolve().parents[1]

def fixture(c,g,f):
    t,m=base_fixture(c,g,f)
    starts=t.time_bin_start_ps/1e9
    t['new_delivered_pairs']=((starts>=20)&(starts<230)).astype(int)*3
    if f.extra_db:t.loc[(starts>=f.start_ms)&(starts<f.end_ms),'new_delivered_pairs']=0
    t['cumulative_delivered_pairs']=t.new_delivered_pairs.cumsum()
    m.update(seed=c['random_seed'],run_id=t.run_id.iloc[0],total_delivered_pairs=int(t.new_delivered_pairs.sum()))
    sim=c['simulation'];length=int(sim['quantum_link_length_km']*1000);att=sim['quantum_attenuation_db_per_m'];orig=1-10**(-length*att/10);new=1-10**(-(length*att+f.extra_db)/10)
    for event in m['intervention_events']:
        apply=event['phase']=='apply'
        for ch in event['changes']:ch.update(before_loss=orig if apply else new,after_loss=new if apply else orig,attenuation_db_per_m=att+f.extra_db/length if apply else att)
    return t,m

def test_split_and_seeds():
    fs=R.families();assert fs==R.families();assert len(fs)==64
    assert Counter(f['cohort'] for f in fs)=={'train':24,'validation_in_range':12,'validation_physical_shift':12,'validation_topology_shift':16}
    seeds=[s for f in fs for s in f['seeds']];assert len(set(seeds))==192;assert min(seeds)>=100000
    assert min(b-a for a,b in zip(sorted(seeds),sorted(seeds)[1:]))>=20
    assert {f['topology'] for f in fs if f['cohort']=='train'}==set(R.SEEN)
    assert {f['topology'] for f in fs if f['cohort']=='validation_topology_shift'}==set(R.NOVEL)

def test_physical_groups():
    fs=R.families();fields=('link_km','delay_ms','coherence_s','request_memory')
    def tup(f):return tuple(f[k] for k in fields)
    train={tup(f) for f in fs if f['cohort']=='train'};val={tup(f) for f in fs if f['cohort']!='train'};assert not train&val;assert len(train)==24
    inrange={f['physical_id']:f for f in fs if f['cohort']=='validation_in_range'}
    novel=[f for f in fs if f['cohort']=='validation_topology_shift'];assert len({f['physical_id'] for f in novel})==8
    for f in novel:
        orig=inrange[f['physical_id']];assert tup(f)==tup(orig);assert (f['start_ms'],f['end_ms'])==(orig['start_ms'],orig['end_ms'])
    assert Counter(f['physical_id'] for f in novel)=={f['physical_id']:2 for f in novel}

def test_plan_config_and_ring():
    p=R.make_plan(ROOT,{'role':R.ROLE});assert len(p['configs'])==768
    assert len(R.make_plan(ROOT,{'role':R.ROLE},True)['configs'])==60
    assert R.GRAPHS['ring5'].path()==(1,2,3);assert R.GRAPHS['chain5'].path()==(1,2,3,4,5)
    for f in p['families']:
        assert f['end_ms']+50<=230
        g=R.GRAPHS[f['topology']];c=R.config(ROOT,f,f['seeds'][0],'sham');assert len(c['simulation']['memory_sizes'])==g.n

def test_family_resume_and_corruption(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[0]
    R.generate_family(ROOT,d,f,'abc',fixture);target=d/'families'/f['family'];R.check_family(target,f,'abc')
    R.generate_family(ROOT,d,f,'abc',lambda *a:pytest.fail('must resume'))
    (target/'metrics.csv').write_text('corrupt')
    with pytest.raises(ValueError):R.generate_family(ROOT,d,f,'abc',fixture)

def test_bad_prefix_rejected(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[0]
    def bad(c,g,iv):
        t,m=fixture(c,g,iv)
        if iv.extra_db:t.loc[0,'r1_raw_memories']-=1;t.loc[0,'r1_occupied_memories']+=1;t.loc[0,'r1_nonraw_fraction']=1/c['simulation']['memory_sizes']['r1']
        return t,m
    with pytest.raises(AssertionError):R.generate_family(ROOT,d,f,'abc',bad)
    assert not list((d/'families').iterdir())

def test_smoke_complete(tmp_path,monkeypatch):
    (tmp_path/'configs').mkdir();(tmp_path/'configs/pilot.yaml').write_bytes((ROOT/'configs/pilot.yaml').read_bytes())
    monkeypatch.setattr(R,'audit',lambda root:{'role':R.ROLE})
    R.seal(tmp_path,True);d,p,h=R.load_plan(tmp_path,True)
    for f in p['families']:R.generate_family(tmp_path,d,f,h,fixture)
    R.finalize(d,p,h);R.verify_complete(d,p,h)
    assert R.read(d/'complete.json')['runs']==60
    (d/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):R.verify_complete(d,p,h)

def test_zero_unapproved_retained(tmp_path):
    d=tmp_path/'dataset';(d/'families').mkdir(parents=True);f=R.families()[0]
    def unapproved(c,g,iv):
        t,m=fixture(c,g,iv);t['new_delivered_pairs']=0;t['cumulative_delivered_pairs']=0;t['request_approved_so_far']=False;m.update(total_delivered_pairs=0,request_approved=False);return t,m
    R.generate_family(ROOT,d,f,'abc',unapproved)
    p=d/'families'/f['family'];R.check_family(p,f,'abc');metrics=pd.read_csv(p/'metrics.csv')
    assert len(metrics)==36 and not metrics.request_approved.any() and metrics.sham_pre_pairs.eq(0).all() and metrics.zero_bin_fraction.eq(1).all()
