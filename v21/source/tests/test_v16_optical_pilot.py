import importlib.util
from pathlib import Path
from types import SimpleNamespace
import math
import pandas as pd
import pytest
from simshift_q.simulation.v16_optical_pilot import OpticalIntervention, LossController, PS_PER_MS

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('v16_pilot_cli',ROOT/'scripts/run_v16_optical_pilot.py')
cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)


def channel():
    return SimpleNamespace(name='qc_r2_m2',distance=1000,attenuation=.00001,loss=1-10**(-.01/10),delay=5000)


def test_optical_loss_and_restore():
    c=channel();old=(c.attenuation,c.loss,c.delay);tl=SimpleNamespace(now=lambda:105*PS_PER_MS)
    ctrl=LossController(tl,[c],20);ctrl.apply()
    assert math.isclose(1-c.loss,(1-old[1])*.01)
    assert c.delay==old[2]
    tl.now=lambda:155*PS_PER_MS;ctrl.restore();ctrl.verify(OpticalIntervention(extra_db=20))
    assert (c.attenuation,c.loss,c.delay)==old


def test_sham_no_numeric_change():
    c=channel();old=vars(c).copy();tl=SimpleNamespace(now=lambda:105*PS_PER_MS)
    ctrl=LossController(tl,[c],0);ctrl.apply();assert vars(c)==old
    tl.now=lambda:155*PS_PER_MS;ctrl.restore();ctrl.verify(OpticalIntervention());assert vars(c)==old


def test_intervention_validation():
    sim={'time_bin_ms':5,'request_start_ms':20,'request_end_ms':230}
    OpticalIntervention().validate(sim)
    for x in (OpticalIntervention(start_ms=106),OpticalIntervention(end_ms=235),OpticalIntervention(extra_db=float('nan')),OpticalIntervention(channels=('unknown',))):
        with pytest.raises(ValueError):x.validate(sim)


def test_controller_rejects_bad_order_and_wrong_time():
    c=channel();tl=SimpleNamespace(now=lambda:104*PS_PER_MS);ctrl=LossController(tl,[c],3)
    with pytest.raises(RuntimeError):ctrl.restore()
    ctrl.apply();tl.now=lambda:155*PS_PER_MS;ctrl.restore()
    with pytest.raises(AssertionError):ctrl.verify(OpticalIntervention(extra_db=3))


def fake_trace(seed,case='sham'):
    return pd.DataFrame({'run_id':[f'{seed}_{case}']*50,'seed':[seed]*50,'time_bin_start_ps':[i*5*PS_PER_MS for i in range(50)],'time_bin_end_ps':[(i+1)*5*PS_PER_MS for i in range(50)],'new_delivered_pairs':[2]*50,'request_approved_so_far':[True]*50})


def test_phase_and_prefix():
    a=fake_trace(1);b=fake_trace(1,'severe');b.loc[21:30,'new_delivered_pairs']=0
    cli.compare_prefix(a,b);stats=cli.phase_summary(b)
    assert stats['pre']['pairs']==10 and stats['degradation']['pairs']==0 and stats['recovery']['pairs']==20
    b.loc[20,'new_delivered_pairs']=0
    with pytest.raises(AssertionError):cli.compare_prefix(a,b)


def test_fixture_export_and_corruption(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'audit',lambda root:{'role':cli.ROLE,'fixture':True})
    monkeypatch.setattr(cli,'config_for',lambda root,seed:{'experiment_name':'v16','random_seed':seed})
    def simulate(cfg,intervention):
        x=fake_trace(cfg['random_seed'],cfg['experiment_name']);return x,{'total_delivered_pairs':int(x.new_delivered_pairs.sum())}
    monkeypatch.setattr(cli,'run_dynamic_pilot',simulate)
    cli.run(tmp_path,False);cli.verify(tmp_path)
    with pytest.raises(FileExistsError):cli.run(tmp_path,False)
    p=tmp_path/'results/benchmarks/v16_optical_pilot_development/phase_metrics.csv';p.write_text('corrupt')
    with pytest.raises(ValueError):cli.verify(tmp_path)
