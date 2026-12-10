/// <reference types="vite/client" />
import {staticRequest} from './static-api';
export async function apiFetch(url:string,init?:RequestInit):Promise<Response>{
 if(import.meta.env.MODE!=='pages')return fetch(url,init);
 const r=staticRequest(url);
 const res=await fetch(import.meta.env.BASE_URL+'research-data/'+r.file,init);
 if(!res.ok)throw Error(`Archive data unavailable (${res.status}): ${r.file}`);
 if(!r.origin)return res;
 const data=await res.json(),window=data[r.origin];
 if(!window)throw Error('Forecast origin unavailable');
 return new Response(JSON.stringify(window),{headers:{'Content-Type':'application/json'}});
}
