// Serve the production Pages build under the exact repository subpath, with no Node API.
import {chromium} from 'playwright';
import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
const base='http://127.0.0.1:4192/SimShift-Q/';
const server=spawn(process.execPath,['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','4192','--strictPort','--base','/SimShift-Q/'],{stdio:'inherit'});
let browser;
try{
 let ready=false;for(let i=0;i<60;i++){if(server.exitCode!==null)throw Error('Preview exited');try{if((await fetch(base)).ok){ready=true;break}}catch{}await new Promise(r=>setTimeout(r,500));}assert.ok(ready);
 browser=await chromium.launch({headless:true});
 for(const viewport of [{width:1366,height:768},{width:390,height:844}]){
  const page=await browser.newPage({viewport,reducedMotion:'reduce'});const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));page.on('requestfailed',r=>{if(!r.failure()?.errorText?.includes('ERR_ABORTED'))errors.push(r.url()+': '+r.failure()?.errorText)});page.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())});
  const routes={home:'.automatic-hero',research:'.research-narrative .research-result',lab:'.exhibit-grid',about:'.creator-strip',network:'.optical-lab',forecast:'.forecast-stage',benchmarks:'.benchmark-settings',risk:'.risk-outcomes',methodology:'.protocol-stages',archive:'.digest-list article'};
  for(const [route,selector] of Object.entries(routes)){await page.goto(base+'#/'+route,{waitUntil:'domcontentloaded'});await page.locator(selector).first().waitFor({state:'visible',timeout:45000});assert.equal(await page.locator('.site-status').getAttribute('data-state'),'ready');assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),`Overflow ${route} at ${viewport.width}`);}
  await page.goto(base+'#/forecast?cohort=confirmation_topology_shift&topology=ring5&setting=novel_017');await page.locator('.forecast-stage').waitFor({state:'visible'});assert.equal(await page.locator('.site-status').getAttribute('data-state'),'ready');
  assert.deepEqual(errors,[]);await page.close();console.log(`PAGES BROWSER VERIFIED: ${viewport.width}x${viewport.height}, all 10 routes`);
 }
}finally{await browser?.close();server.kill();}
