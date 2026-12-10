export const PRIMARY='confirmation_topology_shift', MEAN='mean_over_seeds', GUARDED='adjacency_free_guarded', PERSISTENCE='last_value';
export type Loss={model:string;mean:number|null;physical_groups:number};
export type PhysicalLoss={model:string;physical_id:string;topology:string;value:number|null};
export type Pair={candidate:string;reference:string;gain:number|null;ci_low:number|null;ci_high:number|null;physical_groups:number;wins:number;cohort:string;reference_mae?:number|null};
export type BenchmarkData={summary:Loss[];paired:Pair[];physical:PhysicalLoss[];breakdown:PhysicalLoss[];cohortEvidence:Pair[]};
export const valid=(v:unknown):v is number=>typeof v==='number'&&Number.isFinite(v);
export function comparison(a:number|null|undefined,b:number|null|undefined){if(!valid(a)||!valid(b))return null;const gain=b-a,relative=b>0?gain/b*100:null;return {gain,relative,winner:gain>0?'a':gain<0?'b':'tie'} as const}
// Always express B minus A; reversed intervals require negation AND swapping bounds.
export function archivedPair(rows:Pair[],a:string,b:string){if(a===b)return null;const p=rows.find(r=>r.candidate===a&&r.reference===b)||rows.find(r=>r.candidate===b&&r.reference===a);if(!p||!valid(p.gain)||!valid(p.ci_low)||!valid(p.ci_high))return null;return p.candidate===a?{gain:p.gain,low:p.ci_low,high:p.ci_high}:{gain:-p.gain,low:-p.ci_high,high:-p.ci_low}}
export function settingLosses(rows:PhysicalLoss[],id:string,top:string){return rows.filter(r=>r.physical_id===id&&r.topology===top&&valid(r.value))}
export function settingGains(rows:PhysicalLoss[],top='all',a=GUARDED,b=PERSISTENCE){const ids=[...new Set(rows.filter(r=>r.topology===top).map(r=>r.physical_id))].sort();return ids.flatMap(id=>{const r=settingLosses(rows,id,top),x=r.find(v=>v.model===a)?.value,y=r.find(v=>v.model===b)?.value;return valid(x)&&valid(y)?[{id,a:x,b:y,gain:y-x}]:[]})}
export function breakdownGains(rows:PhysicalLoss[],id:string,a=GUARDED,b=PERSISTENCE){return [...new Set(rows.map(r=>r.topology))].sort().flatMap(top=>settingGains(rows.filter(r=>r.physical_id===id),top,a,b).map(r=>({...r,topology:top})))}
export function matchingSetting<T extends {physical_id:string}>(rows:T[],id:string){return id?rows.filter(r=>r.physical_id===id):rows}
