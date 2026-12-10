// The static transport uses the same query parameters as the local read-only API.
export function staticRequest(path:string){
 const u=new URL(path,'https://simshift.invalid'),p=u.searchParams;
 const c=p.get('cohort')??'confirmation_topology_shift',t=p.get('topology')??'all',s=p.get('seed')??'mean_over_seeds';
 const safe=(x:string)=>{if(!/^[a-zA-Z0-9_-]+$/.test(x))throw Error('Invalid archive selection');return x};
 const file=(...parts:string[])=>parts.map(safe).join('/')+'.json';
 switch(u.pathname){
 case '/api/meta':return {file:'meta.json'};
 case '/api/health':return {file:'health.json'};
 case '/api/dashboard':return {file:file('dashboard',c,t,s)};
 case '/api/benchmarks':return {file:file('benchmarks',c,t,s)};
 case '/api/runs':return {file:file('runs',c,t,s)};
 case '/api/risk':return {file:file('risk',c,t,s,p.get('model')??'graph_transformer')};
 case '/api/forecast':return {file:file('forecast',s,p.get('run')??''),origin:safe(p.get('origin')??'')};
 default:throw Error('Unknown archive endpoint');
 }
}
