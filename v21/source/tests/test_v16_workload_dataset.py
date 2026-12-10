from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import sys
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_v16_workload_dataset as D
from simshift_q.simulation.v16_workload_pilot import WorkloadProbe, WorkloadController, PS_PER_MS

def fixture(c,w):
    class Clock:
        t=0
        def now(self):return self.t
    class App:
        memory_counter=0
        reservation_result=True
        def start(self,*args):pass
    t=Clock();a=App();b=App();sim=c['simulation'];ctrl=WorkloadController(t,b,w,sim['request_fidelity']);spare=sim['memory_sizes']['r3']-sim['request_memory_size']
    routers={r:SimpleNamespace(resource_manager=SimpleNamespace(memory_manager=[SimpleNamespace(state='RAW')]*n)) for r,n in sim['memory_sizes'].items()}
    probe=WorkloadProbe(t,routers,a,run_id=c['experiment_name'],seed=c['random_seed'],controller=ctrl)
    for i in range(1,51):
        start=(i-1)*5
        if start==w.submit_ms:
            t.t=start*PS_PER_MS;ctrl.submit()
            if w.memories:
                t.t+=PS_PER_MS;ctrl.record_result(SimpleNamespace(initiator='r2',responder='r3',start_time=w.start_ms*PS_PER_MS,end_time=w.end_ms*PS_PER_MS,memory_size=w.memories),w.memories<=spare)
        if 20<=start<230:a.memory_counter+=4
        if w.start_ms<=start<w.end_ms and ctrl.status=='approved':b.memory_counter+=w.memories
        t.t=i*5*PS_PER_MS-1;probe.capture(i,i*5*PS_PER_MS)
    ctrl.verify()
    return pd.DataFrame(probe.rows),dict(config=c,workload=asdict(w),seed=c['random_seed'],simulator_version='1.3.1',primary_approved=True,competing_status=ctrl.status,primary_pairs=a.memory_counter,competing_pairs=b.memory_counter,competing_events=ctrl.events)

def test_family_alignment():
    fs=D.families();a=D.A.families();assert len(fs)==48
    assert [f['cohort'] for f in fs]==[f['cohort'] for f in a]
    assert len({s for f in fs for s in f['seeds']})==144
    assert not {s for f in fs for s in f['seeds']}&{s for f in a for s in f['seeds']}
    for f,g in zip(fs,a):
        assert f['base_family']==g['family']
        for k in ('link_km','delay_ms','coherence_s','request_memory'):assert f[k]==g[k]

def test_capacity_and_phase_contract():
    for f in D.families():
        for case in D.CASES:
            c=D.config(ROOT,f,f['seeds'][0],case);w=D.workload(f,case);w.validate(c['simulation'])
            assert c['simulation']['memory_sizes']['r3']-f['request_memory']==f['spare']
            assert c['simulation']['memory_sizes']['r2']-2*f['request_memory']>=f['spare']
            assert w.memories==(dict(sham=0,light=f['spare']//2,full_spare=f['spare'],overcapacity=f['spare']+1)[case])
        assert D.phases(f)['post_overlap'][1]<=230

def test_actual_status_and_response():
    f=D.families()[0]
    for case in D.CASES:
        c=D.config(ROOT,f,f['seeds'][0],case);w=D.workload(f,case);t,m=fixture(c,w)
        assert D.validate(t,m,c,w)==(None if case=='sham' else 1.)
        assert D.stats(t,f)['overlap']['competing_mean']==(w.memories if case in ('light','full_spare') else 0)
        if case=='sham':control=t
        else:D.prefix(control,t,f)
        m['primary_pairs']+=1
        with pytest.raises(ValueError):D.validate(t,m,c,w)

def test_prefix_detects_divergence():
    f=D.families()[0];s=f['seeds'][0];a,_=fixture(D.config(ROOT,f,s,'sham'),D.workload(f,'sham'));b,_=fixture(D.config(ROOT,f,s,'light'),D.workload(f,'light'))
    b.loc[0,'new_delivered_pairs']=1
    with pytest.raises(AssertionError):D.prefix(a,b,f)

def test_seal_resume_and_corruption(tmp_path,monkeypatch):
    monkeypatch.setattr(D,'audit',lambda r:{'role':D.ROLE});monkeypatch.setattr(D.B,'config',lambda r,s,c:original_config(ROOT,s,c))
    D.seal(tmp_path,True);dest,p,h=D.load(tmp_path,True);f=p['families'][0]
    D.generate_family(tmp_path,dest,f,h,runner=fixture)
    D.generate_family(tmp_path,dest,f,h,runner=lambda *a:pytest.fail('should skip completed family'))
    D.finalize(dest,p,h);D.verify_complete(dest,p,h)
    assert pd.read_csv(dest/'admission.csv').runs.sum()==12
    with pytest.raises(FileExistsError):D.seal(tmp_path,True)
    (dest/'families'/f['family']/'metrics.csv').write_text('broken')
    with pytest.raises(ValueError):D.verify_complete(dest,p,h)

original_config=D.B.config

def test_plan_tamper(tmp_path,monkeypatch):
    monkeypatch.setattr(D,'audit',lambda r:{'role':D.ROLE});monkeypatch.setattr(D.B,'config',lambda r,s,c:original_config(ROOT,s,c))
    D.seal(tmp_path,True);dest=tmp_path/D.SMOKE
    (dest/'plan.json').write_text('{}')
    with pytest.raises(ValueError):D.load(tmp_path,True)
