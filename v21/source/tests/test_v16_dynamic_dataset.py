from pathlib import Path
import sys
import json
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_dynamic_dataset as d


def test_family_design():
    fs=d.families();assert fs==d.families()
    assert len(fs)==48
    assert pd.Series([f['cohort'] for f in fs]).value_counts().to_dict()=={'train':32,'validation_in_range':8,'validation_shift':8}
    assert len({tuple(f[k] for k in ('link_km','delay_ms','coherence_s','request_memory')) for f in fs})==48
    seeds=[s for f in fs for s in f['seeds']];assert len(set(seeds))==144
    assert min(b-a for a,b in zip(sorted(seeds),sorted(seeds)[1:]))>=5
    assert all(f['end_ms']+50<=230 and f['start_ms']>=85 for f in fs)
    assert all(f['link_km']>=2 for f in fs if f['cohort']=='validation_shift')
    assert len(d.CASES)*len(seeds)==576


def fixture(root):
    # Use an actual archived pilot configuration, but simulate no photons here.
    (root/'configs').mkdir();(root/'configs/pilot.yaml').write_bytes((Path(__file__).resolve().parents[1]/'configs/pilot.yaml').read_bytes())
    (root/'families').mkdir();return d.families()[0]


def fake_run(cfg,iv):
    seed=cfg['random_seed'];run=cfg['experiment_name'];rows=[];cum=0
    for i in range(1,51):
        a=(i-1)*5;b=i*5;y=0 if iv.start_ms<=a<iv.end_ms and iv.extra_db else 2;cum+=y
        r=dict(run_id=run,seed=seed,bin_index=i,time_bin_start_ps=a*d.PS_PER_MS,time_bin_end_ps=b*d.PS_PER_MS,observed_at_ps=b*d.PS_PER_MS-1,new_delivered_pairs=y,cumulative_delivered_pairs=cum,request_approved_so_far=True)
        for node in ('r1','r2','r3'):
            r.update({f'{node}_raw_memories':8,f'{node}_occupied_memories':0,f'{node}_entangled_memories':0,f'{node}_purified_memories':0,f'{node}_total_memories':8,f'{node}_nonraw_fraction':0.})
        rows.append(r)
    return pd.DataFrame(rows),dict(config=cfg,seed=seed,simulator_version='1.3.1',total_delivered_pairs=cum,intervention_events=[dict(phase='apply',time_ps=iv.start_ms*d.PS_PER_MS),dict(phase='restore',time_ps=iv.end_ms*d.PS_PER_MS)])


def test_family_resume_and_corruption(tmp_path):
    f=fixture(tmp_path);d.generate_family(tmp_path,tmp_path,f,'abc',fake_run)
    path=tmp_path/'families'/f['family'];p=d.check_family(path,f,'abc');assert p['runs']==12
    assert len(pd.read_csv(path/'metrics.csv'))==36
    d.generate_family(tmp_path,tmp_path,f,'abc',lambda *_:pytest.fail('must not rerun'))
    (path/'metrics.csv').write_text('bad')
    with pytest.raises(ValueError,match='Corrupted'):d.check_family(path,f,'abc')


def test_prefix_failure_no_commit(tmp_path):
    f=fixture(tmp_path)
    def wrong(cfg,iv):
        trace,m=fake_run(cfg,iv)
        if iv.extra_db:trace.loc[0,'r1_nonraw_fraction']=.25
        return trace,m
    with pytest.raises(AssertionError):d.generate_family(tmp_path,tmp_path,f,'abc',wrong)
    assert not list((tmp_path/'families').iterdir())


def test_complete_integrity(tmp_path):
    f=fixture(tmp_path);d.generate_family(tmp_path,tmp_path,f,'abc',fake_run)
    plan={'families':[f]};d.finalize(tmp_path,plan,'abc');d.verify_complete(tmp_path,plan,'abc')
    assert d.read(tmp_path/'complete.json')['runs']==12
    (tmp_path/'REPORT.md').write_text('bad')
    with pytest.raises(ValueError,match='Summary corrupted'):d.verify_complete(tmp_path,plan,'abc')


def test_plan_seal(tmp_path,monkeypatch):
    fixture(tmp_path);monkeypatch.setattr(d,'audit',lambda root:{'role':d.ROLE})
    d.seal(tmp_path);dest,p,h=d.load_plan(tmp_path,False);assert len(p['configs'])==576
    with pytest.raises(FileExistsError):d.seal(tmp_path)
    p['families'][0]['start_ms']=90;d.json_write(dest/'plan.json',p)
    with pytest.raises(ValueError,match='Plan or provenance'):d.load_plan(tmp_path,False)
