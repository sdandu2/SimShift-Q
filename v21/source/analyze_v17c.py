"""Read-only post-confirmation analysis. Run: python analyze_v17c.py INPUT.zip --out analysis"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score

C='confirmation_topology_shift'; P='confirmation_physical_shift'; I='confirmation_in_range'
COHORTS=[I,P,C]; LABELS=['In-range','Physical shift','Topology shift']
M='adjacency_free_guarded'; B='last_value'; AVG='mean_over_seeds'
NAMES={'adjacency_free_guarded':'Adjacency-free guarded','graph_transformer_guarded':'Graph Transformer guarded','adjacency_free_anchored':'Adjacency-free anchored','graph_transformer_anchored':'Graph Transformer anchored','last_value':'Persistence','adjacency_free_median':'Adjacency-free median','graph_transformer_median':'Graph Transformer median','adjacency_free':'Adjacency-free','graph_transformer':'Graph Transformer','histgb_pooled':'HistGB','rolling_16':'Rolling 16','zero':'Zero','train_prevalence':'Training prevalence'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('archive',type=Path); ap.add_argument('--out',type=Path,default=Path('v17c_analysis')); args=ap.parse_args()
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True); figs=out/'figures'; figs.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        if len(set(z.namelist()))!=len(z.namelist()): raise ValueError('Duplicate archive names')
        provenance=json.loads(z.read('provenance.json')); primary=json.loads(z.read('primary.json'))
        if provenance['smoke'] or provenance['role']!='V17B_INDEPENDENT_FROZEN_CONFIRMATION': raise ValueError('Not full confirmation')
        if set(z.namelist())!=set(provenance['output_sha256'])|{'provenance.json'}: raise ValueError('Inventory differs')
        for name,h in provenance['output_sha256'].items():
            with z.open(name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=h: raise ValueError('Hash mismatch: '+name)
        def read(name): return pd.read_csv(io.BytesIO(z.read(name)))
        s=read('summary.csv'); p=read('paired.csv'); ph=read('physical_mean_losses.csv'); ps=read('physical_seed_losses.csv'); r=read('risk_operating_points.csv')
        a=s[(s.training_seed==AVG)&(s.topology=='all')]; pa=p[(p.training_seed==AVG)&(p.kind=='point_active')&(p.metric=='ae')&(p.reference==B)&(p.candidate==M)]
        subset=ph.query("kind=='point_active' and metric=='ae' and topology=='all' and cohort==@C")
        q=subset.pivot(index='physical_id',columns='model',values='value'); g=q[B]-q[M]
        sel=provenance['selection']; rng=np.random.default_rng(sel['bootstrap_seed']); draws=sel['bootstrap_draws']; boot=g.to_numpy()[rng.integers(0,len(g),(draws,len(g)))].mean(axis=1); lo,hi=np.quantile(boot,[.025,.975])
        result=dict(baseline_mae=float(q[B].mean()),candidate_mae=float(q[M].mean()),gain=float(g.mean()),ci_low=float(lo),ci_high=float(hi),physical_groups=len(g),wins=int((g>0).sum()),relative_gain_pct=float(100*g.mean()/q[B].mean()),status='CRITERION_MET' if lo>0 else 'CRITERION_NOT_MET')
        for k,v in result.items():
            if isinstance(v,(int,float)): np.testing.assert_allclose(v,primary[k],rtol=0,atol=1e-10,err_msg=k)
            elif v!=primary[k]: raise ValueError('Primary differs: '+k)
        (out/'primary_reproduction.json').write_text(json.dumps(result,indent=2)+'\n')
        keys=['kind','cohort','topology','metric','model','physical_id']; reagg=ps.groupby(keys).value.mean().sort_index(); original=ph.set_index(keys).value.sort_index(); pd.testing.assert_index_equal(reagg.index,original.index); np.testing.assert_allclose(reagg,original,rtol=1e-12,atol=1e-12)
        point=a.query("kind=='point_active' and metric=='ae'").pivot(index='model',columns='cohort',values='mean')[COHORTS].sort_values(C); point.to_csv(out/'point_mae.csv'); a.query("kind=='point_active' and metric=='bias'").pivot(index='model',columns='cohort',values='mean')[COHORTS].to_csv(out/'point_bias.csv')
        a.query("kind=='point_all' and metric=='ae'").pivot(index='model',columns='cohort',values='mean')[COHORTS].to_csv(out/'point_all_mae.csv')
        pa.to_csv(out/'persistence_comparisons.csv',index=False)
        p[(p.training_seed==AVG)&(p.topology=='all')].to_csv(out/'secondary_paired_comparisons.csv',index=False)
        q[[B,M]].assign(gain=g).sort_values('gain').to_csv(out/'physical_gains.csv'); p.query("kind=='point_active' and metric=='ae' and topology=='all' and reference==@B and candidate==@M").to_csv(out/'seed_comparisons.csv',index=False)
        fail=ph[(ph.kind=='point_active')&(ph.metric=='ae')&(ph.cohort==C)&(ph.physical_id==g.idxmin())&ph.model.isin([B,M])]
        f=fail.pivot(index='topology',columns='model',values='value'); f.assign(gain=f[B]-f[M]).to_csv(out/'nonwinning_setting.csv')
        seedfail=ps[(ps.kind=='point_active')&(ps.metric=='ae')&(ps.cohort==C)&(ps.physical_id==g.idxmin())&(ps.topology=='all')&ps.model.isin([B,M])].pivot(index='training_seed',columns='model',values='value'); seedfail.assign(gain=seedfail[B]-seedfail[M]).to_csv(out/'nonwinning_setting_by_seed.csv')
        quant=a.query("kind=='quantile_active'").pivot(index=['model','metric'],columns='cohort',values='mean')[COHORTS]; quant.to_csv(out/'interval_metrics.csv')
        risk=r[(r.topology=='all')&(r.policy=='fixed_0p5')].groupby(['cohort','model'])[['ap','auroc','brier','log_loss','windows','positives']].mean(); risk.to_csv(out/'risk_metrics.csv')
        ops=r[r.topology=='all'].groupby(['cohort','model','policy'])[['sensitivity','fpr','precision']].mean(); ops.to_csv(out/'risk_operating_points.csv')
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.bbox':'tight','svg.fonttype':'none'})
        def save(fig,name):
            for ext in ['png','svg']: fig.savefig(figs/f'{name}.{ext}',dpi=300)
            plt.close(fig)
        # Actual physical-level gains, not individual confidence intervals.
        fig,ax=plt.subplots(figsize=(7.6,5.8)); gs=g.sort_values(); ax.barh(gs.index,gs,color=['#b64a4a' if v<0 else '#287b83' for v in gs]); ax.axvline(0,color='black',lw=.8); ax.axvline(g.mean(),color='#a15d00',ls='--',label=f'Mean {g.mean():.3f}'); ax.set(xlabel='Persistence MAE minus candidate MAE',title='Primary cohort: paired gains by physical setting'); ax.legend(); save(fig,'01_physical_gains')
        fig,ax=plt.subplots(figsize=(7.6,3.6)); t=pa[pa.topology=='all'].set_index('cohort').loc[COHORTS]; y=np.arange(3); ax.errorbar(t.gain,y,xerr=[t.gain-t.ci_low,t.ci_high-t.gain],fmt='o',capsize=4,color='#287b83'); ax.axvline(0,color='black',lw=.8); ax.set(yticks=y,yticklabels=LABELS,xlabel='Absolute MAE gain (95% paired bootstrap CI)',title='Persistence comparison across cohorts'); ax.invert_yaxis(); save(fig,'02_cohort_gain')
        fig,ax=plt.subplots(figsize=(8,5.4)); vals=point[C].sort_values(ascending=False); ax.barh([NAMES[x] for x in vals.index],vals,color=['#287b83' if x==M else '#b18a56' if x==B else '#8392a0' for x in vals.index]); ax.set(xlabel='Active-step MAE (lower is better)',title='Unseen-topology point forecasting comparison'); save(fig,'03_point_benchmark')
        fig,ax=plt.subplots(figsize=(7.6,3.6)); t=pa[(pa.cohort==C)&pa.topology.isin(['chain5','branch5','ring5','chorded_ring5'])].sort_values('gain'); y=np.arange(len(t)); ax.errorbar(t.gain,y,xerr=[t.gain-t.ci_low,t.ci_high-t.gain],fmt='o',capsize=4,color='#287b83'); ax.axvline(0,color='black',lw=.8); ax.set(yticks=y,yticklabels=t.topology,xlabel='MAE gain (descriptive 95% CI)',title='Topology-specific gains'); save(fig,'04_topology_gain')
        fig,ax=plt.subplots(figsize=(7.2,3.5)); t=p[(p.cohort==C)&(p.topology=='all')&(p.kind=='point_active')&(p.metric=='ae')&(p.reference==B)&(p.candidate==M)].copy(); y=np.arange(len(t)); ax.errorbar(t.gain,y,xerr=[t.gain-t.ci_low,t.ci_high-t.gain],fmt='o',capsize=4,color='#287b83'); ax.axvline(0,color='black',lw=.8); ax.set(yticks=y,yticklabels=t.training_seed,xlabel='MAE gain (95% paired bootstrap CI)',title='Frozen seed stability'); ax.invert_yaxis(); save(fig,'05_seed_stability')
        fig,ax=plt.subplots(figsize=(7.8,4.1)); cov=quant.xs('covered',level='metric')[COHORTS].T; cov.index=LABELS; cov.rename(columns=NAMES).plot.bar(ax=ax,rot=0); ax.axhline(.8,color='black',ls='--',label='Nominal 80%'); ax.set(ylabel='Active-step coverage',ylim=(0,1),title='Prediction interval coverage'); ax.legend(fontsize=8,ncol=2); save(fig,'06_interval_coverage')
        fig,ax=plt.subplots(figsize=(7.4,4.2)); gt=ops.xs('graph_transformer',level='model').fpr.unstack('policy').loc[COHORTS,['inrange_fpr_0.01','inrange_fpr_0.05']]*100; gt.index=LABELS; gt.columns=['1% target','5% target']; gt.plot.bar(ax=ax,rot=0); ax.axhline(1,color='#777',ls=':'); ax.axhline(5,color='#777',ls='--'); ax.set(ylabel='Observed FPR (%)',title='Frozen alert budget transfer'); save(fig,'07_alert_budget')
        # Curves are individual seeds (not pooled predictions or ensembles).
        colors={'graph_transformer':'#287b83','adjacency_free':'#6d648d','histgb_pooled':'#a15d00'}
        fig1,ax1=plt.subplots(figsize=(7,4.6)); fig2,ax2=plt.subplots(figsize=(7,4.6)); prevalence=None
        for seed in provenance['training_seeds']:
            d=pd.read_csv(io.BytesIO(z.read(f'{seed}_risk.csv.gz')),compression='gzip'); d=d[(d.cohort==C)&d.eligible]
            for model,color in colors.items():
                x=d[d.model==model]; yy=x.zero.astype(int); prob=x.probability; prevalence=yy.mean(); apv=average_precision_score(yy,prob); auc=roc_auc_score(yy,prob)
                row=r[(r.training_seed==seed)&(r.cohort==C)&(r.topology=='all')&(r.policy=='fixed_0p5')&(r.model==model)].iloc[0]; np.testing.assert_allclose([apv,auc],[row.ap,row.auroc],atol=1e-10,rtol=0)
                pre,rec,_=precision_recall_curve(yy,prob); fpr,tpr,_=roc_curve(yy,prob); label=NAMES[model] if seed==provenance['training_seeds'][0] else None
                ax1.plot(rec,pre,color=color,alpha=.55,lw=1,label=label); ax2.plot(fpr,tpr,color=color,alpha=.55,lw=1,label=label)
        ax1.axhline(prevalence,color='gray',ls='--',label='Event prevalence'); ax1.set(xlabel='Recall',ylabel='Precision',title='Risk PR curves: individual frozen seeds',xlim=(0,1),ylim=(0,1.02)); ax1.legend(fontsize=8); save(fig1,'08_risk_pr')
        ax2.plot([0,1],[0,1],ls='--',color='gray',label='Chance'); ax2.set(xlabel='False-positive rate',ylabel='True-positive rate',title='Risk ROC curves: individual frozen seeds',xlim=(0,1),ylim=(0,1.02)); ax2.legend(fontsize=8); save(fig2,'09_risk_roc')
        audit={'archive_sha256':None,'verified_outputs':len(provenance['output_sha256']),'physical_seed_aggregation_reproduced':True,'primary_reproduced':True,'topology_risk_ap_auroc_reproduced':True,'reference_lock_sha256':provenance['reference_lock_sha256'],'plan_sha256':provenance['plan_sha256'],'complete_sha256':provenance['complete_sha256'],'source_sha256':provenance['source_sha256']}
    with args.archive.open('rb') as f: audit['archive_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'analysis_audit.json').write_text(json.dumps(audit,indent=2)+'\n'); print(json.dumps(result,indent=2)); print('V17-C ANALYSIS COMPLETE:',out)
if __name__=='__main__': main()
