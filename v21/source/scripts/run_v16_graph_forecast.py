"""V16-E1: matched graph vs adjacency-free temporal forecasting, development only."""
from __future__ import annotations
import argparse, copy, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import joblib
import run_v16_topology_dataset as D
ROOT=Path(__file__).resolve().parents[1]
OUT=Path('results/benchmarks/v16_graph_forecast_development')
ROLE='V16E1_GRAPH_FORECAST_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_graph_forecast.py','docs/V16E1_GRAPH_FORECAST.md','tests/test_v16_graph_forecast.py')
PLAN='e9609d66582a5984e2638eb5f6d752988c4346704ffe96e2e683b8932acb405b'
PINS={'scripts/run_v16_topology_dataset.py':'c6bde26042599d34de4c3c5b1dbcd220c45056520f3736cb9b98b5d26e24e323','docs/V16D2_TOPOLOGY_DATASET.md':'6885321a2be5a81e02f9ae59c8ce6452b7c97aaa03ef96e6a3398c8d0866b798','tests/test_v16_topology_dataset.py':'6d215fbd2227280c3bd995f298fc30b6b39450e94890ca3a9f407b01045a97df'}
SEED=31; N=5; SCALE=16.; ORIGINS=np.arange(16,46); TAUS=np.array([.1,.5,.9])
COHORTS={'train':8640,'validation_in_range':4320,'validation_physical_shift':4320,'validation_topology_shift':5760}

def audit(root):
    for rel,h in PINS.items():
        if D.sha(root/rel)!=h:raise ValueError('D2 source mismatch '+rel)
    dest,plan,h=D.load_plan(root,False)
    if h!=PLAN or plan['smoke'] or len(plan['families'])!=64:raise ValueError('Unexpected D2 plan')
    D.verify_complete(dest,plan,h)
    return dest,plan,dict(role=ROLE,plan_sha256=h,complete_sha256=D.sha(dest/'complete.json'),reference_lock_sha256=plan['reference_lock_sha256'],source_sha256={**PINS,**{r:D.sha(root/r) for r in SOURCES}})

# Inputs: x (window,time,node,9), adjacency, real-node mask, global history,
# known future schedule, target. Metadata (including fault timing) is never fed.
def windows(t,c,g,origins=ORIGINS):
    D.D1.validate_graph_trace(t,c,g);s=c['simulation'];origins=np.asarray(origins,int)
    if not len(origins) or min(origins)<16 or max(origins)>45 or g.n>N:raise ValueError('History/graph budget')
    path=g.path();adj=np.zeros((N,N),np.float32);mask=np.arange(N)<g.n
    for a,b in g.edges:adj[a-1,b-1]=adj[b-1,a-1]=1
    node=np.zeros((50,N,9),np.float32)
    for i in range(1,g.n+1):
        name=f'r{i}';cap=s['memory_sizes'][name]
        node[:,i-1,:4]=t[[f'{name}_{k}_memories' for k in ('raw','occupied','entangled','purified')]].to_numpy()/cap
        node[:,i-1,4:]=[float(i==g.source),float(i==g.destination),float(i in path),cap/16,adj[i-1].sum()/4]
    raw=t.new_delivered_pairs.to_numpy(np.float32);gl=np.zeros((50,7),np.float32)
    gl[:,0]=raw/SCALE;gl[:,1]=t.request_approved_so_far.to_numpy(np.float32)
    gl[:,2:]=[g.n/5,(len(path)-1)/4,s['quantum_link_length_km'],s['classical_delay_ms']/.1,np.log2(s['coherence_time_s']/.01)]
    # Nominal configuration and static route are known; no effective loss or fault metadata.
    gl=np.concatenate([gl,np.full((50,1),s['request_memory_size']/8,np.float32)],1)
    starts=origins[:,None]*5+np.arange(5)[None,:]*5;mid=starts+2.5
    sched=np.stack([(mid>=s['request_start_ms'])&(mid<s['request_end_ms']),np.maximum(s['request_start_ms']-mid,0)/250,np.maximum(s['request_end_ms']-mid,0)/250],-1).astype('f')
    y=np.stack([raw[o:o+5] for o in origins]);x=np.stack([node[o-16:o] for o in origins]);h=np.stack([gl[o-16:o] for o in origins]);a=np.repeat(adj[None],len(origins),0);m=np.repeat(mask[None],len(origins),0)
    if not all(np.isfinite(v).all() for v in (x,h,sched,y)) or (y<0).any() or (y[sched[:,:,0]==0]!=0).any():raise ValueError('Invalid forecast inputs/targets')
    return x,a,m,h,sched,y

def collect(root,dest,plan):
    arrays=[[] for _ in range(6)];rows=[]
    for f in plan['families']:
        g=D.GRAPHS[f['topology']];folder=dest/'families'/f['family']
        for seed in f['seeds']:
            first=None
            for case,db in D.CASES.items():
                stem=f'{seed}_{case}';t=pd.read_csv(folder/f'{stem}.csv');meta=D.read(folder/f'{stem}.json');c=D.config(root,f,seed,case);iv=D.Fault(f['start_ms'],f['end_ms'],db)
                D.D1.check_run(t,meta,c,g,iv)
                if meta['seed']!=seed or not t.run_id.eq(meta['run_id']).all():raise ValueError('Run identity differs')
                v=windows(t,c,g)
                if first is None:first=v
                else:
                    pre=ORIGINS*5<=f['start_ms']
                    if any(not np.array_equal(a[pre],b[pre]) for a,b in zip(v[:5],first[:5])):raise ValueError('Pre-intervention inputs differ')
                for a,b in zip(arrays,v):a.append(b)
                for o in ORIGINS:
                    time=int(o)*5;end=time+25;start=f['start_ms'];stop=f['end_ms']
                    phase='onset_boundary' if time<=start<end else 'recovery_boundary' if time<=stop<end else 'pre' if end<=start else 'degraded' if time>start and end<=stop else 'recovered'
                    rows.append({k:f[k] for k in ('family','physical_id','topology','cohort')}|dict(seed=seed,case=case,run_id=meta['run_id'],origin=int(o),phase=phase))
    info=pd.DataFrame(rows);data=tuple(np.concatenate(a) for a in arrays)+(info,)
    if info.cohort.value_counts().to_dict()!=COHORTS or info.run_id.nunique()!=768 or info.duplicated(['run_id','origin']).any():raise ValueError('Window inventory differs')
    check_split(subset(data,info.cohort.eq('train')),subset(data,info.cohort.ne('train')),False)
    return data

def subset(d,mask):
    m=np.asarray(mask,bool);return tuple(x[m] for x in d[:-1])+(d[-1].loc[m].reset_index(drop=True),)

def check_split(train,val,selection=True):
    a,b=train[-1],val[-1]
    if set(a.cohort)!={'train'} or ('train' in set(b.cohort)) or (selection and set(b.cohort)!={'validation_in_range'}) or set(a.physical_id)&set(b.physical_id) or set(a.family)&set(b.family):raise ValueError('Split leakage')
    if set(a.topology)-set(D.SEEN) or set(b.loc[b.cohort.eq('validation_topology_shift'),'topology'])&set(a.topology):raise ValueError('Topology leakage')


def mixing(adj,mask,graph):
    valid=mask[:,None,:]&mask[:,:,None];eye=torch.eye(mask.shape[1],dtype=torch.bool,device=mask.device)[None]
    weights=(adj>0)&valid if graph else valid&~eye
    weights=weights.to(adj.dtype);return weights/weights.sum(-1,keepdim=True).clamp_min(1)


def pool(z,x,mask):
    # Same readout in both models. Source, destination and route flags are observable.
    real=mask[:,None,:].expand(-1,x.shape[1],-1);groups=[real,real&(x[...,6]>.5),real&(x[...,4]>.5),real&(x[...,5]>.5)]
    return torch.cat([(z*g[...,None]).sum(2)/g.sum(2,keepdim=True).clamp_min(1) for g in groups],-1)

class GraphTemporal(nn.Module):
    def __init__(self,graph):
        super().__init__();self.graph=graph;self.node=nn.Linear(9,16);self.msg=nn.ModuleList([nn.Linear(32,16) for _ in range(2)]);self.mix=nn.Linear(64+8,32);self.pos=nn.Parameter(torch.randn(1,16,32)*.02)
        self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True,norm_first=True,activation='gelu'),2,norm=nn.LayerNorm(32),enable_nested_tensor=False)
        self.query=nn.Linear(3,32);self.hpos=nn.Parameter(torch.randn(1,5,32)*.02);self.cross=nn.MultiheadAttention(32,4,batch_first=True,dropout=.1);self.norm=nn.LayerNorm(32);self.count=nn.Linear(32,1);self.quant=nn.Linear(32,3);self.risk=nn.Linear(32,1)
    def forward(self,x,a,m,h,s):
        weights=mixing(a,m,self.graph);valid=m[:,None,:,None];z=F.gelu(self.node(x))*valid
        for layer in self.msg:z=(z+F.gelu(layer(torch.cat([z,torch.einsum('bij,btjd->btid',weights,z)],-1))))*valid
        z=self.temporal(self.mix(torch.cat([pool(z,x,m),h],-1))+self.pos);q=self.query(s)+self.hpos;z=self.norm(q+self.cross(q,z,z,need_weights=False)[0]);active=s[...,0]>.5
        point=F.softplus(self.count(z).squeeze(-1))*SCALE*active
        v=self.quant(z);median=F.softplus(v[...,1]);qs=torch.stack([median*torch.sigmoid(v[...,0]),median,median+F.softplus(v[...,2])],-1)*SCALE*active[...,None]
        risk=self.risk((z*active[...,None]).sum(1)/active.sum(1,keepdim=True).clamp_min(1)).squeeze(-1)
        return point,qs,risk


def truth(y,s):
    active=s[...,0]>.5;eligible=active.sum(1)>=2;zero=((y*active).sum(1)==0);return active,eligible,zero

def loss(outputs,y,s):
    p,q,r=outputs;active,eligible,zero=truth(y,s);den=active.sum().clamp_min(1);err=(y[...,None]-q)/SCALE;taus=q.new_tensor(TAUS)
    return (((p-y)/SCALE).square()*active).sum()/den + .5*(torch.maximum(taus*err,(taus-1)*err)*active[...,None]).sum()/(3*den)+.25*(F.binary_cross_entropy_with_logits(r,zero.float(),reduction='none')*eligible).sum()/eligible.sum().clamp_min(1)

def tensors(d):return tuple(torch.from_numpy(x) for x in d[:-1])

def predict(m,d):
    m.eval();parts=[[],[],[]];t=tensors(d)
    with torch.inference_mode():
        for i in range(0,len(t[0]),128):
            p,q,r=m(*(a[i:i+128] for a in t[:5]));
            for ls,v in zip(parts,(p,q,r.sigmoid())):ls.append(v.numpy())
    return tuple(np.concatenate(x) for x in parts)

def fit(train,sel,graph,quick):
    check_split(train,sel);torch.manual_seed(SEED);m=GraphTemporal(graph);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);loader=DataLoader(TensorDataset(*tensors(train)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED));curve=[];best=float('inf');state=None;be=0
    for e in range(1,(2 if quick else 30)+1):
        m.train();total=0
        for x,a,mask,h,s,y in loader:
            opt.zero_grad();l=loss(m(x,a,mask,h,s),y,s)
            if not torch.isfinite(l):raise ValueError('Nonfinite loss')
            l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=float(l.detach())*len(x)
        p,_,_=predict(m,sel);active=sel[4][...,0]>.5;v=float(np.abs(p-sel[5])[active].mean());curve.append(dict(epoch=e,fit_loss=total/len(train[0]),selection_active_mae=v));print('graph' if graph else 'adjacency_free','epoch',e,'fit',round(curve[-1]['fit_loss'],6),'in-range MAE',round(v,6),flush=True)
        if v<best:best=v;be=e;state=copy.deepcopy(m.state_dict())
        elif e-be>=7:break
    m.load_state_dict(state);return m,curve,be


def flat(d):
    x,a,m,h,s,y=d[:-1];with_pool=pool(torch.from_numpy(x),torch.from_numpy(x),torch.from_numpy(m)).numpy();return np.concatenate([with_pool.reshape(len(x),-1),h.reshape(len(x),-1),s.reshape(len(x),-1)],1)

def classical(train,val,quick):
    check_split(train,val,False);x=flat(train);v=flat(val);y=train[5];a,e,z=truth(y,train[4]);p=np.zeros_like(val[5]);models=[]
    for i in range(5):
        model=HistGradientBoostingRegressor(max_iter=5 if quick else 150,max_leaf_nodes=31,random_state=SEED,early_stopping=False).fit(x[a[:,i]],y[a[:,i],i]);p[:,i]=np.maximum(0,model.predict(v));models.append(model)
    p*=val[4][...,0];prevalence=float(z[e].mean());risk=np.full(len(v),prevalence);classifier=None
    if len(np.unique(z[e]))==2:
        classifier=HistGradientBoostingClassifier(max_iter=5 if quick else 150,max_leaf_nodes=31,random_state=SEED,early_stopping=False).fit(x[e],z[e]);risk=classifier.predict_proba(v)[:,1]
    return p,risk,prevalence,dict(point=models,risk=classifier)


def baselines(val):
    raw=val[3][...,0]*SCALE;active=val[4][...,0];q=np.quantile(raw,TAUS,axis=1,method='inverted_cdf').T[:,None,:]*active[...,None]
    return {'rolling_16':q[...,1],'last_value':raw[:,-1,None]*active,'zero':np.zeros_like(active)},q


def validate(p,q,r,d):
    active=d[4][...,0]>.5
    if p.shape!=d[5].shape or q.shape!=(*p.shape,3) or r.shape!=(len(p),) or not all(np.isfinite(x).all() for x in (p,q,r)) or (p<0).any() or (q<0).any() or (np.diff(q,axis=-1)<0).any() or (p[~active]!=0).any() or (q[~active]!=0).any() or ((r<0)|(r>1)).any():raise ValueError('Invalid predictions')


def ledgers(d,points,quantiles,risks):
    info=d[-1];y=d[5];a,e,z=truth(y,d[4]);n=len(info);base=info.loc[info.index.repeat(5)].reset_index(drop=True);base['step']=np.tile(np.arange(1,6),n);base['actual']=y.ravel();base['active']=a.ravel();ps=[];qs=[];rs=[]
    for name,p in points.items():
        if p.shape!=y.shape or not np.isfinite(p).all() or (p<0).any() or (p[~a]!=0).any():raise ValueError('Invalid point forecast')
        b=base.copy();b['model']=name;b['predicted']=p.ravel();b['ae']=np.abs(p-y).ravel();b['bias']=(p-y).ravel();ps.append(b)
    for name,q in quantiles.items():
        validate(q[...,1],q,np.zeros(n),d);lo,med,hi=np.moveaxis(q,-1,0);b=base.copy();b['model']=name;b['q10']=lo.ravel();b['q50']=med.ravel();b['q90']=hi.ravel();b['covered']=((y>=lo)&(y<=hi)).ravel();b['width']=(hi-lo).ravel();b['interval_score']=(hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)).ravel();err=y[...,None]-q;b['pinball']=np.maximum(TAUS*err,(TAUS-1)*err).mean(-1).ravel();qs.append(b)
    for name,r in risks.items():
        if r.shape!=(n,) or not np.isfinite(r).all() or ((r<0)|(r>1)).any():raise ValueError('Invalid risk')
        b=info.copy();b['model']=name;b['eligible']=e;b['zero']=z;b['probability']=r;b['brier']=(r-z)**2;cl=np.clip(r.astype(float),1e-7,1-1e-7);b['log_loss']=-(z*np.log(cl)+(~z)*np.log1p(-cl));rs.append(b)
    return pd.concat(ps,ignore_index=True),pd.concat(qs,ignore_index=True),pd.concat(rs,ignore_index=True)


def summarize(frame,metrics,ref,candidates):
    summaries=[];paired=[]
    for cohort,c in frame.groupby('cohort'):
        for topo,t in [('all',c),*c.groupby('topology')]:
            # Run then graph-family then physical-id means. Two novel topologies share each setting.
            run=t.groupby(['model','physical_id','family','run_id'])[metrics].mean().reset_index();fam=run.groupby(['model','physical_id','family'])[metrics].mean().reset_index();p=fam.groupby(['model','physical_id'])[metrics].mean().reset_index()
            for metric in metrics:
                wide=p.pivot(index='physical_id',columns='model',values=metric)
                if wide.isna().any().any():raise ValueError('Unmatched physical groups')
                for name in wide:summaries.append(dict(cohort=cohort,topology=topo,metric=metric,model=name,mean=wide[name].mean(),physical_groups=len(wide)))
                if ref not in wide or metric in ('bias','covered','width'):continue
                for name in candidates:
                    if name not in wide or name==ref:continue
                    gain=(wide[ref]-wide[name]).to_numpy();rng=np.random.default_rng(SEED);draw=gain[rng.integers(0,len(gain),size=(20000,len(gain)))].mean(1);lo,hi=np.quantile(draw,[.025,.975]);paired.append(dict(cohort=cohort,topology=topo,metric=metric,reference=ref,candidate=name,gain=gain.mean(),ci_low=lo,ci_high=hi,physical_groups=len(gain),wins=int((gain>0).sum())))
    return pd.DataFrame(summaries),pd.DataFrame(paired)


def risk_pooled(frame):
    rows=[]
    for (cohort,model),c in frame.groupby(['cohort','model']):
        for topo,t in [('all',c),*c.groupby('topology')]:
            y=t.zero.to_numpy(bool);r=t.probability.to_numpy();p=r>=.5;pos=y.sum();neg=(~y).sum();rows.append(dict(cohort=cohort,topology=topo,model=model,windows=len(y),positives=int(pos),prevalence=y.mean(),ap=average_precision_score(y,r) if pos and neg else np.nan,auroc=roc_auc_score(y,r) if pos and neg else np.nan,sensitivity=(p&y).sum()/pos if pos else np.nan,fpr=(p&~y).sum()/neg if neg else np.nan,brier=t.brier.mean(),log_loss=t.log_loss.mean()))
    return pd.DataFrame(rows)


def evaluate(data,quick):
    info=data[-1];train=subset(data,info.cohort.eq('train'));sel=subset(data,info.cohort.eq('validation_in_range'));val=subset(data,info.cohort.ne('train'));models={};curves={};epochs={};points,rollq=baselines(val);qs={'rolling_16':rollq};risks={}
    for name,graph in [('graph_transformer',True),('adjacency_free',False)]:
        model,curve,be=fit(train,sel,graph,quick);p,q,r=predict(model,val);validate(p,q,r,val);models[name]=model;curves[name]=curve;epochs[name]=be;points[name]=p;points[name+'_median']=q[...,1];qs[name]=q;risks[name]=r
    p,r,prevalence,trees=classical(train,val,quick);points['histgb_pooled']=p;risks['histgb_pooled']=r;risks['train_prevalence']=np.full(len(p),prevalence);pl,ql,rl=ledgers(val,points,qs,risks);active=pl[pl.active];qactive=ql[ql.active];eligible=rl[rl.eligible]
    tables={'point_predictions':pl,'quantile_predictions':ql,'risk_predictions':rl,'risk_pooled':risk_pooled(eligible)}
    for key,df,metrics,refs,cands in [('point_all',pl,['ae','bias'],['adjacency_free','histgb_pooled','rolling_16','last_value','zero'],['graph_transformer']),('point_active',active,['ae','bias'],['adjacency_free','histgb_pooled','rolling_16','last_value','zero'],['graph_transformer']),('quantile_active',qactive,['interval_score','pinball','covered','width'],['adjacency_free','rolling_16'],['graph_transformer']),('risk_eligible',eligible,['brier','log_loss'],['adjacency_free','histgb_pooled','train_prevalence'],['graph_transformer'])]:
        ss=[];pp=[]
        for ref in refs:
            a,b=summarize(df,metrics,ref,cands);ss.append(a);pp.append(b)
        tables[key+'_summary']=ss[0];tables[key+'_paired']=pd.concat(pp,ignore_index=True)
    return tables,models,curves,epochs,trees,prevalence


def output(root,quick):return root/Path(str(OUT)+('_smoke' if quick else ''))

def save(root,meta,quick,result,recheck=True):
    dest=output(root,quick)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16e1_',dir=dest.parent))
    try:
        tables,models,curves,epochs,trees,prevalence=result
        for name,t in tables.items():t.to_csv(tmp/(name+'.csv'),index=False,lineterminator='\n')
        for name,m in models.items():torch.save(dict(state_dict=m.state_dict(),graph=m.graph,best_epoch=epochs[name]),tmp/(name+'.pt'));pd.DataFrame(curves[name]).to_csv(tmp/(name+'_curve.csv'),index=False,lineterminator='\n')
        joblib.dump(trees,tmp/'histgb.joblib');params={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
        report='# V16-E1 — graph temporal forecasting, DEVELOPMENT ONLY\n\n'+f'Smoke: {quick}. 80-ms exact history, 25-ms horizon, 24 training graph/configuration families. Nominal physics, static route, node roles, historical approval and schedule available to both learned architectures; no future fault information. Graph uses real adjacency, control all other real nodes. Identical parameters and training, seed 31. Selection by in-range active-step MAE. Topology shift is development only; 8 shared physical settings across 16 graph families. Equal run then family then physical-setting weight; 20,000 exploratory bootstrap draws; no multiplicity adjustment. Positive gain favors graph for loss metrics; coverage/width/bias differences are descriptive. Raw risk at threshold 0.5; pooled overlapping windows not independent. No combined workload interventions.\n\nParameters: {params}; best epochs: {epochs}; training risk prevalence: {prevalence:.6f}\n'
        for name in ('point_all_summary','point_active_summary','point_active_paired','quantile_active_summary','quantile_active_paired','risk_pooled','risk_eligible_paired'):
            t=tables[name];t=t[t.metric.eq('ae')] if name.startswith('point') else t;t=t[t.metric.isin(['interval_score','pinball'])] if name=='quantile_active_paired' else t
            if name=='risk_eligible_paired':t=t[t.metric.eq('brier')]
            report+='\n'+name+':\n'+t.to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode())
        if recheck and audit(root)[2]!=meta:raise ValueError('Upstream changed')
        D.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,parameters=params,best_epochs=epochs,training_prevalence=prevalence,output_sha256={x.name:D.sha(x) for x in tmp.iterdir()}));verify_archive(tmp,meta,quick)
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def verify_archive(dest,meta,quick):
    p=D.read(dest/'provenance.json');expected={'point_predictions.csv','quantile_predictions.csv','risk_predictions.csv','risk_pooled.csv','REPORT.md','histgb.joblib'}|{k+'_'+s+'.csv' for k in ('point_all','point_active','quantile_active','risk_eligible') for s in ('summary','paired')}|{k+s for k in ('graph_transformer','adjacency_free') for s in ('.pt','_curve.csv')}
    if any(p.get(k)!=v for k,v in meta.items()) or p.get('smoke') is not quick or set(p['output_sha256'])!=expected or {x.name for x in dest.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Archive provenance/inventory differs')
    for rel,h in p['output_sha256'].items():
        if D.sha(dest/rel)!=h:raise ValueError('Archive corruption '+rel)
    return p


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);args=p.parse_args();dest,plan,meta=audit(ROOT)
    if args.stage=='audit':print(json.dumps(meta,indent=2));return
    if args.stage=='verify':verify_archive(output(ROOT,False),meta,False);print('V16-E1 VERIFIED — DEVELOPMENT ONLY');return
    quick=args.stage=='smoke'
    if output(ROOT,quick).exists():raise FileExistsError(output(ROOT,quick))
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):result=evaluate(collect(ROOT,dest,plan),quick)
    save(ROOT,meta,quick,result);verify_archive(output(ROOT,quick),meta,quick);print('V16-E1 VERIFIED — DEVELOPMENT ONLY')
if __name__=='__main__':main()
