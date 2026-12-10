import React,{useEffect,useId,useLayoutEffect,useRef} from 'react';
import type {Page} from './navigation';

export function BrandMark(){return <img className="identity-mark" src="/brand.svg" width="44" height="44" alt="" aria-hidden="true"/>}

// The active underline measures the actual link, not a hard-coded column width.
// A visible static underline remains available until measurement succeeds.
export function useNavIndicator(page:Page,menu:boolean){
 const ref=useRef<HTMLElement>(null);
 useLayoutEffect(()=>{const nav=ref.current;if(!nav)return;
  const update=()=>{const active=nav.querySelector<HTMLElement>('.nav-active');if(!active||!nav.offsetWidth||!active.offsetWidth){nav.removeAttribute('data-indicator');return}const r=active.getBoundingClientRect(),n=nav.getBoundingClientRect();nav.style.setProperty('--nav-x',`${r.left-n.left}px`);nav.style.setProperty('--nav-w',`${r.width}px`);nav.setAttribute('data-indicator','ready')};
  update();const observer=typeof ResizeObserver!=='undefined'?new ResizeObserver(update):null;observer?.observe(nav);nav.querySelectorAll('a').forEach(a=>observer?.observe(a));window.addEventListener('resize',update);return()=>{observer?.disconnect();window.removeEventListener('resize',update)};
 },[page,menu]);return ref;
}

// Content is visible by default. No initial hidden state, scroll locking, or delayed clicks.
export function useHomeMotion(page:Page,ready:boolean){
 useEffect(()=>{if(page!=='Overview'||!ready||typeof IntersectionObserver==='undefined'||window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;
  const nodes=document.querySelectorAll<HTMLElement>('.home-main .home-project-grid, .home-main .compact-exhibit .exhibit-grid, .home-main .highlight-row, .home-main .engineering-flow');
  const io=new IntersectionObserver(entries=>{for(const e of entries){if(e.isIntersecting){e.target.classList.add('identity-arrived');io.unobserve(e.target)}}},{threshold:.12});nodes.forEach(n=>io.observe(n));return()=>io.disconnect();
 },[page,ready]);
}

const stages=[
 {title:'Simulate',stack:'Python · SeQUeNCe',copy:'Generate optical network observations under changing conditions.'},
 {title:'Learn',stack:'PyTorch · LightGBM',copy:'Compare forecasting, risk and uncertainty methods.'},
 {title:'Validate',stack:'Frozen Evaluation',copy:'Test generalization on independent data, without refitting.'},
 {title:'Explore',stack:'React · TypeScript · Node.js',copy:'Expose verified results through a read-only research API.'}
];
function StageGlyph({stage}:{stage:number}){const id=useId().replace(/[^a-zA-Z0-9_-]/g,'');return <svg viewBox="0 0 120 80" className="stage-glyph" aria-hidden="true" focusable="false"><defs><radialGradient id={id}><stop stopColor="#2581eb" stopOpacity=".32"/><stop offset="1" stopColor="#2581eb" stopOpacity="0"/></radialGradient></defs><ellipse cx="60" cy="40" rx="58" ry="40" fill={`url(#${id})`}/><path d="M10 19V9H20M100 9H110V19M10 61V71H20M100 71H110V61" fill="none" stroke="#B0CED7" strokeOpacity=".28"/>{stage===0?<><path d="M22 40 48 17 84 23 98 54 56 65 22 40 84 23M48 17 56 65 98 54" fill="none" stroke="#4FB9FC" strokeWidth="1.3"/>{[[22,40],[48,17],[84,23],[98,54],[56,65]].map(([x,y],i)=><g key={i}><circle cx={x} cy={y} r="8" fill="#102B45" stroke="#2581EB"/><circle cx={x} cy={y} r="3.5" fill="#B0CED7"/></g>)}</>:stage===1?<>{[0,1,2].map(i=><g key={i}>{[0,1,2].map(j=><path key={j} d={`M${22+i*30} ${22+j*18}L${52+i*30} ${40+(i%2?1:-1)*(j-1)*18}`} stroke="#4FB9FC" opacity=".35" fill="none"/>)}</g>)}{[0,1,2,3].map(i=><g key={i}>{[0,1,2].map(j=><circle key={j} cx={22+i*26} cy={22+j*18} r="4" fill={i===3?'#B0CED7':'#4FB9FC'} stroke="#102B45"/>)}</g>)}</>:stage===2?<><path d="M18 61H103M35 12V65" stroke="#B0CED7" strokeOpacity=".4" strokeDasharray="3 4"/><path d="M49 37H91M49 30V44M91 30V44" fill="none" stroke="#4FB9FC" strokeWidth="2"/><circle cx="70" cy="37" r="5" fill="#B0CED7"/><path d="m79 54 7 7 15-18" fill="none" stroke="#4FB9FC" strokeWidth="2" strokeLinecap="round"/></>:<><rect x="18" y="15" width="84" height="51" rx="4" fill="#102B45" stroke="#4FB9FC"/><path d="M18 26H102M24 21H28M31 21H35" stroke="#B0CED7"/><path d="M27 54 38 43 49 48 61 35 73 45 94 32" stroke="#4FB9FC" strokeWidth="2" fill="none"/><path d="M27 57H94" stroke="#B0CED7" opacity=".4"/></>}</svg>}
export function EngineeringStory({onAbout}:{onAbout:()=>void}){return <section className="home-engineering identity-engineering"><div className="content-width"><div className="home-section-heading"><div><span className="eyebrow">04 / The Engineering</span><h2>From Simulation to <em>Intelligence.</em></h2></div><button className="secondary-btn" onClick={onAbout}>Explore the Architecture <span aria-hidden="true">↗</span></button></div><p className="engineering-lede">One end-to-end research system: simulation, machine learning, independent confirmation and a full-stack application.</p><ol className="engineering-flow" aria-label="Research system architecture">{stages.map((s,i)=><li key={s.title}><span className="pipeline-kicker">0{i+1} / {['INPUT','MODEL','EVIDENCE','INTERFACE'][i]}</span><StageGlyph stage={i}/><h3>{s.title}</h3><p>{s.copy}</p><small>{s.stack}</small>{i<stages.length-1&&<span className="pipeline-connector" aria-hidden="true"><svg viewBox="0 0 32 14"><path d="M0 7H27M23 3l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.4"/><path className="flow-signal" d="M0 7H24" stroke="#B0CED7" strokeWidth="2" strokeDasharray="5 30"/></svg></span>}</li>)}</ol><div className="engineering-proof"><div><strong>372</strong><span>Research Tests Passed</span><small>V18 Full Local Test Suite</small></div><div><strong>333</strong><span>Clean Source Tests Passed</span><small>Isolated CPU-Only Environment</small></div><div><strong>16</strong><span>Verified Archive Outputs</span><small>Hash Checks at API Startup</small></div></div></div></section>}
export function FooterField(){const pts=Array.from({length:100},(_,i)=>{const t=i*2.39996,r=6+Math.sqrt(i)*7;return [100+Math.cos(t)*r,67+Math.sin(t)*r*.7]});return <svg className="footer-field" viewBox="0 0 200 134" aria-hidden="true" focusable="false"><path d="M33 67 100 20 167 67 100 114Z M33 67H167M100 20V114" stroke="#2581EB" fill="none" opacity=".28"/>{pts.map(([x,y],i)=><circle key={i} cx={x} cy={y} r={i%7===0?1.8:.8} fill={i%3===0?'#B0CED7':'#4FB9FC'} opacity={.18+(i%9)*.065}/>)}</svg>}
