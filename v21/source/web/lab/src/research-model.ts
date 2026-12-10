export type RecordCounts=Record<string,number>;
export type DigestRecord={name:string;digest:string;group:'Output'|'Source'|'Identity'};
export const recordLabels:Record<string,string>={summary:'Summary Metrics',paired:'Paired Comparisons',physical_mean_losses:'Physical-Setting Mean Losses',physical_seed_losses:'Physical-Setting Seed Losses',risk_operating_points:'Risk Operating Points'};
export function totalRecords(counts:RecordCounts){return Object.values(counts).reduce((a,b)=>a+b,0)}
export function digestRecords(output:Record<string,string>,source:Record<string,string>,identities:Record<string,string>):DigestRecord[]{return ([['Identity',identities],['Output',output],['Source',source]] as const).flatMap(([group,values])=>Object.entries(values).map(([name,digest])=>({name,digest,group})));}
export function filterDigests(rows:DigestRecord[],group:'All'|DigestRecord['group'],query:string){const q=query.trim().toLowerCase();return rows.filter(r=>(group==='All'||group===r.group)&&`${r.name} ${r.digest}`.toLowerCase().includes(q));}
export function intervalCoverage(rows:Record<string,unknown>[],model:string){const r=rows.filter(r=>r.cohort==='confirmation_topology_shift'&&r.topology==='all'&&r.training_seed==='mean_over_seeds'&&r.kind==='quantile_active'&&r.metric==='covered'&&r.model===model);return r.length===1&&typeof r[0].mean==='number'&&Number.isFinite(r[0].mean)&&r[0].mean>=0&&r[0].mean<=1?r[0].mean:null;}
export function primaryRule(low:unknown){return typeof low==='number'&&Number.isFinite(low)?low>0:null}
