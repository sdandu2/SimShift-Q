export type Observation=readonly [number,number];
export type RiskCounts={tp:number;fp:number;fn:number;tn:number};
export type Mission='detect'|'budget'|'shift';
export const GRAPH='graph_transformer', FIXED='fixed_0p5', TARGET='inrange_fpr_0.05';
export const IN_RANGE='confirmation_in_range', PHYSICAL='confirmation_physical_shift', TOPOLOGY='confirmation_topology_shift';
export const evidenceCohorts=[IN_RANGE,PHYSICAL,TOPOLOGY];
export function rate(a:number,b:number){return b>0?a/b:null}
export function riskCounts(obs:readonly Observation[],threshold:number):RiskCounts{if(!Number.isFinite(threshold)||threshold<0||threshold>1)throw Error('Invalid threshold');let tp=0,fp=0,fn=0,tn=0;for(const [s,y] of obs){if(!Number.isFinite(s)||s<0||s>1||(y!==0&&y!==1))throw Error('Invalid archived risk observation');if(s>=threshold){if(y===1)tp++;else fp++}else if(y===1)fn++;else tn++}return {tp,fp,fn,tn}}
export function riskRates(c:RiskCounts){return {recall:rate(c.tp,c.tp+c.fn),fpr:rate(c.fp,c.fp+c.tn),precision:rate(c.tp,c.tp+c.fp)}}
export function histogram(obs:readonly Observation[],size=30){const bins=Array.from({length:size},()=>[0,0]);for(const [s,y] of obs){if(!Number.isFinite(s)||s<0||s>1||(y!==0&&y!==1))throw Error('Invalid archived risk observation');bins[Math.min(size-1,Math.floor(s*size))][y]++}return bins}
export function missionPassed(m:Mission,c:RiskCounts){const r=riskRates(c);if(m==='detect')return r.recall!==null&&r.recall>=.8;if(m==='budget')return r.fpr!==null&&r.fpr<=.05&&r.recall!==null&&r.recall>=.15;return false}
export type OperatingRow={model:string;policy:string;cohort:string;topology:string;training_seed:string|number;fpr:number|null;auroc:number|null;threshold:number|null};
export function meanEvidence(rows:OperatingRow[],cohort:string,policy=TARGET,key:'fpr'|'auroc'='fpr'){const a=rows.filter(r=>r.cohort===cohort&&r.topology==='all'&&r.model===GRAPH&&r.policy===policy);if(a.length!==3||['31','43','73'].some(s=>a.filter(r=>String(r.training_seed)===s).length!==1)||a.some(r=>typeof r[key]!=='number'||!Number.isFinite(r[key])))return null;return a.reduce((n,r)=>n+Number(r[key]),0)/3}
export function pointerThreshold(x:number,left:number,width:number){return width>0?Math.round(Math.max(0,Math.min(1,(x-left)/width))*1000)/1000:0}
