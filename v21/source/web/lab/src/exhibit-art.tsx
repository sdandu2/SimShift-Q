import React,{useId} from 'react';

// Original schematic illustrations; never quantitative evidence.
export function ExhibitArt({kind}:{kind:string}){
 const uid=useId().replace(/[^a-zA-Z0-9_-]/g,'');
 const id=(suffix:string)=>`${uid}-${suffix}`;
 const ref=(suffix:string)=>`url(#${id(suffix)})`;
 const nodes=[[27,79],[87,29],[87,130],[170,45],[170,112],[244,79]];
 const edges=[[0,1],[0,2],[1,3],[1,4],[2,4],[3,5],[4,5]];
 return <svg className="lab-art" viewBox="0 0 270 158" aria-hidden="true" focusable="false">
  <defs>
   <radialGradient id={id('halo')}><stop stopColor="#2581EB" stopOpacity=".28"/><stop offset="1" stopColor="#2581EB" stopOpacity="0"/></radialGradient>
   <linearGradient id={id('beam')}><stop stopColor="#2581EB"/><stop offset=".62" stopColor="#4FB9FC"/><stop offset="1" stopColor="#B0CED7"/></linearGradient>
   <linearGradient id={id('band')} x1="0" y1="0" x2="0" y2="1"><stop stopColor="#4FB9FC" stopOpacity=".32"/><stop offset="1" stopColor="#2581EB" stopOpacity=".04"/></linearGradient>
   <radialGradient id={id('node')}><stop stopColor="#f2faff"/><stop offset=".35" stopColor="#B0CED7"/><stop offset="1" stopColor="#4FB9FC"/></radialGradient>
   <pattern id={id('grid')} width="18" height="18" patternUnits="userSpaceOnUse"><path d="M18 0H0V18" stroke="#B0CED7" strokeOpacity=".065" strokeWidth=".6" fill="none"/></pattern>
  </defs>
  <ellipse cx="135" cy="79" rx="133" ry="78" fill={ref('halo')}/><rect x="5" y="5" width="260" height="148" rx="8" fill={ref('grid')}/>
  <path d="M6 22V6H22M248 6H264V22M6 136V152H22M248 152H264V136" fill="none" stroke="#B0CED7" strokeOpacity=".35"/>
  {kind==='network'?<>
   {edges.map(([a,b],i)=><g key={i}><line x1={nodes[a][0]} y1={nodes[a][1]} x2={nodes[b][0]} y2={nodes[b][1]} stroke="#2581EB" strokeWidth="6" opacity=".12"/><line x1={nodes[a][0]} y1={nodes[a][1]} x2={nodes[b][0]} y2={nodes[b][1]} stroke={ref('beam')} strokeWidth="1.2" opacity=".75"/></g>)}
   <path className="art-route" d="M27 79L87 29L170 112L244 79" stroke="#d5efff" strokeWidth="2.1" strokeDasharray="10 205" strokeLinecap="round" fill="none"/>
   {nodes.map(([x,y],i)=><g key={i}><circle cx={x} cy={y} r="20" stroke="#4FB9FC" strokeOpacity=".22" strokeDasharray="2 5" fill="none"/><circle cx={x} cy={y} r="13" fill="#102b45" stroke="#4FB9FC" strokeOpacity=".7"/><circle cx={x} cy={y} r="6.5" fill={ref('node')}/></g>)}
   <text x="12" y="148" className="art-label">Signal / Routing</text>
  </>:kind==='wave'?<>
   <path d="M10 107 C35 83 45 88 65 96S90 103 111 76" fill="none" stroke="#B0CED7" strokeWidth="1.8"/>
   <path d="M111 76 C132 39 144 33 166 50S192 68 211 30S247 17 260 25L260 95C235 85 224 92 211 108S183 114 166 100S130 108 111 76Z" fill={ref('band')} stroke="#2581EB" strokeOpacity=".4"/>
   <path className="art-wave" d="M111 76 C132 63 144 55 166 74S192 89 211 67S246 44 260 60" fill="none" stroke={ref('beam')} strokeWidth="2.8" strokeLinecap="round"/>
   <path d="M111 76 C132 86 144 85 166 74S192 55 211 76S246 90 260 82" stroke="#B0CED7" strokeWidth="1.2" strokeDasharray="4 5" fill="none"/>
   <line x1="111" y1="17" x2="111" y2="133" stroke="#B0CED7" strokeOpacity=".55" strokeDasharray="3 5"/><circle cx="111" cy="76" r="5" fill={ref('node')}/><circle className="art-wave-end" cx="260" cy="60" r="4" fill="#B0CED7"/>
   <text x="12" y="148" className="art-label">Observe</text><text x="122" y="148" className="art-label">Forecast / +25 ms</text>
  </>:<>
   {Array.from({length:17},(_,i)=>{const h=8+94*Math.exp(-Math.pow((i-5)/3.7,2));return <rect key={i} x={13+i*14.5} y={127-h} width="10" height={h} rx="2" fill={i>8?ref('beam'):'#2581EB'} opacity={i>8?.95:.57}/>})}
   <g className="art-threshold"><rect x="143" y="16" width="16" height="113" fill="#4FB9FC" opacity=".10"/><path d="M151 17V130" stroke="#B0CED7" strokeWidth="1.8" strokeDasharray="4 4"/><path d="M145 13H157L151 21Z" fill="#B0CED7"/><circle cx="151" cy="80" r="12" fill="#102b45" fillOpacity=".9" stroke="#4FB9FC"/><path d="M146 80H156M151 75V85" stroke="#B0CED7"/></g>
   <path d="M12 130H260" stroke="#B0CED7" strokeOpacity=".4"/><text x="12" y="148" className="art-label">Score / Alert Threshold</text>
  </>}
 </svg>
}
