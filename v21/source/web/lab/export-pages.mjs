// Build immutable static API responses from the pinned V17-B archive. No inference.
import {loadResearch,readZip,gzipRows} from './server.ts';
import {staticRequest} from './src/static-api.ts';
import {createHash} from 'node:crypto';
import {createReadStream,existsSync,mkdirSync,writeFileSync,statSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import assert from 'node:assert/strict';
const archive=process.env.SIMSHIFT_ARCHIVE;
if(!archive)throw Error('Set SIMSHIFT_ARCHIVE to the original V17-B ZIP');
const digest=createHash('sha256');for await(const chunk of createReadStream(archive))digest.update(chunk);
assert.equal(digest.digest('hex'),'aefdb4fc69fee3081e4aaa72af26cffe67408e3d15a7aba8e4d7687b2b883c53','Archive SHA-256 mismatch');
const out=resolve('dist/research-data');assert.ok(existsSync('dist/index.html'),'Build first');assert.ok(!existsSync(out),'Existing static data; rebuild first');
const data=loadResearch(archive),zip=readZip(archive),seeds=['31','43','73'],models=['graph_transformer','adjacency_free','histgb_pooled','train_prevalence'];
let files=0,bytes=0,windows=0;
function save(path,value){const dest=resolve(out,path);assert.ok(dest.startsWith(out+'/')||dest.startsWith(out+'\\'));assert.ok(!existsSync(dest),'Duplicate export '+path);mkdirSync(dirname(dest),{recursive:true});const body=JSON.stringify(value);writeFileSync(dest,body);files++;bytes+=statSync(dest).size;}
function saveAPI(endpoint,params,value){save(staticRequest('/api/'+endpoint+'?'+new URLSearchParams(params)).file,value)}
const scopes=Object.entries(data.meta.cohorts).flatMap(([cohort,tops])=>tops.map(topology=>({cohort,topology})));
save('meta.json',data.meta);save('health.json',{status:'ok',mode:'frozen',read_only:true});
for(const {cohort,topology} of scopes)for(const seed of [...seeds,'mean_over_seeds']){const p={cohort,topology,seed};saveAPI('dashboard',p,data.dashboard(cohort,topology,seed));saveAPI('benchmarks',p,data.benchmarks(cohort,topology,seed));}
console.log('Static summaries exported:',files);
const number=s=>{const n=Number(s);assert.ok(Number.isFinite(n),'Invalid ledger value');return n};
for(const seed of seeds){
 const runs=new Map();
 for(const {cohort,topology} of scopes){const p={cohort,topology,seed};const r=await data.runs(cohort,topology,seed);saveAPI('runs',p,r);for(const x of r)runs.set(x.run_id,x);for(const model of models)saveAPI('risk',{...p,model},await data.exploreRisk(cohort,topology,seed,model));}
 assert.equal(runs.size,1248);
 // One pass per ledger per seed, rather than re-inflating the archive for every window.
 const groups=new Map();
 for await(const r of gzipRows(zip.read(`${seed}_point.csv.gz`))){
  assert.ok(runs.has(r.run_id));let run=groups.get(r.run_id);if(!run){run={};groups.set(r.run_id,run)}
  const origin=number(r.origin),step=number(r.step);assert.ok(origin>=16&&origin<=45&&step>=1&&step<=5);
  let w=run[origin];if(!w)w=run[origin]={seed,run:r.run_id,origin,topology:r.topology,physical_id:r.physical_id,phase:r.phase,case:r.case,steps:Array(5).fill(null)};
  let x=w.steps[step-1];if(!x)x=w.steps[step-1]={step,actual:number(r.actual),active:r.active==='True',predictions:{},q10:null,q90:null};
  assert.equal(x.actual,number(r.actual));assert.equal(x.active,r.active==='True');assert.ok(!(r.model in x.predictions));x.predictions[r.model]=number(r.predicted);
 }
 for await(const r of gzipRows(zip.read(`${seed}_quantile.csv.gz`),',rolling_16,')){
  if(r.model!=='rolling_16')continue;const x=groups.get(r.run_id)[number(r.origin)].steps[number(r.step)-1];assert.equal(x.q10,null);x.q10=number(r.q10);x.q90=number(r.q90);
 }
 // Compare against the original API at the first, interior and last origins for each seed.
 const sample=[...runs.keys()][0];for(const origin of [16,30,45])assert.deepEqual(groups.get(sample)[origin],await data.forecast(seed,sample,origin));
 for(const [run,group] of groups){assert.deepEqual(Object.keys(group).map(Number),[...runs.get(run).origins].sort((a,b)=>a-b));assert.equal(Object.keys(group).length,30);for(const w of Object.values(group)){assert.ok(w.steps.every(x=>x&&Object.keys(x.predictions).length===12&&x.q10!==null&&x.q90!==null));windows++;}saveAPI('forecast',{seed,run,origin:'16'},group);}
 assert.equal(groups.size,1248);console.log('Static seed exported:',seed,'runs:',groups.size);
}
assert.equal(windows,112320);assert.ok(bytes<900_000_000,'Static data exceeds deployment budget');
console.log(`PAGES DATA VERIFIED: ${files} JSON files; ${windows} archived windows; ${bytes} bytes`);
