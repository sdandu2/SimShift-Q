from pathlib import Path
from types import SimpleNamespace
import sys
import pandas as pd
import pytest
from simshift_q.simulation.v16_workload_pilot import Workload, WorkloadController, WorkloadProbe, validate_workload_trace, PS_PER_MS
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_v16_workload_pilot as P

class Clock:
    t=85*PS_PER_MS
    def now(self):return self.t
class App:
    memory_counter=0
    def start(self,*args):self.args=args

ORIGINAL_CONFIG=P.config
def cfg():return ORIGINAL_CONFIG(ROOT,82001,'sham')
def reservation(n):return SimpleNamespace(initiator='r2',responder='r3',start_time=105*PS_PER_MS,end_time=155*PS_PER_MS,memory_size=n)

def test_workload_contract():
    sim=cfg()['simulation']
    for n in P.CASES.values():Workload(n).validate(sim)
    for w in [Workload(-1),Workload(9),Workload(2,86),Workload(2,105),Workload(2,85,105,235)]:
        with pytest.raises(ValueError):w.validate(sim)

def test_admission_callback():
    for approved in [True,False]:
        t=Clock();a=App();c=WorkloadController(t,a,Workload(2),.8);c.submit()
        assert a.args==('r3',105*PS_PER_MS,155*PS_PER_MS,2,.8) and c.status=='pending'
        t.t+=PS_PER_MS;c.record_result(reservation(2),approved);c.verify()
        assert c.status==('approved' if approved else 'rejected')
        with pytest.raises(ValueError):c.record_result(reservation(2),approved)

def test_sham_and_bad_callback():
    t=Clock();a=App();c=WorkloadController(t,a,Workload(),.8);c.submit();c.verify();assert not hasattr(a,'args')
    c=WorkloadController(t,a,Workload(2),.8);c.submit()
    with pytest.raises(ValueError):c.record_result(reservation(4),True)
    with pytest.raises(ValueError):c.verify()
    t.t=105*PS_PER_MS;c.record_result(reservation(2),True)
    with pytest.raises(ValueError):c.verify()

def fixture_trace(n):
    c=cfg();t=Clock();a=App();b=App();w=Workload(n);ctrl=WorkloadController(t,b,w,.8)
    routers={r:SimpleNamespace(resource_manager=SimpleNamespace(memory_manager=[SimpleNamespace(state='RAW')]*m)) for r,m in c['simulation']['memory_sizes'].items()}
    a.reservation_result=True
    probe=WorkloadProbe(t,routers,a,run_id='fixture',seed=82001,controller=ctrl)
    for i in range(1,51):
        if i==18:
            t.t=85*PS_PER_MS;ctrl.submit()
            if n:t.t+=PS_PER_MS;ctrl.record_result(reservation(n),n<=4)
        t.t=i*5*PS_PER_MS-1
        if 5<=i<=46:a.memory_counter+=4 if not (n in (2,4) and 22<=i<=31) else 3
        if n in (2,4) and 22<=i<=31:b.memory_counter+=n
        probe.capture(i,i*5*PS_PER_MS)
    ctrl.verify();df=pd.DataFrame(probe.rows);validate_workload_trace(df,c['simulation'],w,ctrl.status)
    return df,dict(simulator_version='1.3.1',primary_approved=True,competing_status=ctrl.status,primary_pairs=a.memory_counter,competing_pairs=b.memory_counter,competing_events=ctrl.events)

def test_trace_and_prefix():
    a,_=fixture_trace(0);b,_=fixture_trace(2);P.compare_prefix(a,b)
    assert P.metrics(b)['overlap']['competing_mean']==2
    assert P.metrics(b)['overlap']['primary_mean']==3
    b.loc[0,'new_delivered_pairs']=1
    with pytest.raises(AssertionError):P.compare_prefix(a,b)

def test_reject_invalid_counts():
    d,m=fixture_trace(5);d.loc[21,'competing_new_pairs']=1
    with pytest.raises(ValueError):validate_workload_trace(d,cfg()['simulation'],Workload(5),m['competing_status'])

def test_export_and_verify(tmp_path,monkeypatch):
    monkeypatch.setattr(P,'audit',lambda root:{'role':P.ROLE});monkeypatch.setattr(P,'config',lambda root,seed,case:cfg())
    monkeypatch.setattr(P,'run_workload',lambda cfg,w:fixture_trace(w.memories))
    monkeypatch.setattr(P,'run_three_node_pilot',lambda cfg:(fixture_trace(0)[0].drop(columns=P.EXTRA),{}))
    P.run(tmp_path,True);P.verify(tmp_path,True)
    dest=P.destination(tmp_path,True);assert len(pd.read_csv(dest/'phase_metrics.csv'))==16
    with pytest.raises(FileExistsError):P.run(tmp_path,True)
    (dest/'REPORT.md').write_text('corrupted')
    with pytest.raises(ValueError):P.verify(tmp_path,True)
