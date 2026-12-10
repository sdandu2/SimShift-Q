// Presentation only. Never apply to run IDs, hashes, API keys, or long prose.
const minor=new Set(['a','an','the','and','or','but','as','at','by','for','in','of','on','per','to','vs','via','with']);
const technical:Record<string,string>={mae:'MAE',fpr:'FPR',auroc:'AUROC',ap:'AP',api:'API',cpu:'CPU',gpu:'GPU',ui:'UI',svg:'SVG',sha256:'SHA256',ms:'ms',db:'dB',pytorch:'PyTorch',lightgbm:'LightGBM',histgb:'HistGB',sequence:'SeQUeNCe',typescript:'TypeScript',javascript:'JavaScript',simshift:'SimShift',q:'Q'};
export function displayTitle(s:string):string {
 const words=[...s.matchAll(/[A-Za-z]+(?:['’][A-Za-z]+)*/g)];
 let i=0;return s.replace(/[A-Za-z]+(?:['’][A-Za-z]+)*/g,(w:string,offset:number)=>{
  const n=i++,low=w.toLowerCase();if(technical[low])return technical[low];
  if(/[a-z][A-Z]/.test(w))return w;
  if(minor.has(low)&&n!==0&&n!==words.length-1&&!/[:·/—]\s*$/.test(s.slice(0,offset)))return low;
  return low[0].toUpperCase()+low.slice(1);
 });
}
