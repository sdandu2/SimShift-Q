export const scenes = ['Field','Network','Forecast'] as const;
export type Scene = typeof scenes[number];
export function predictionDirection(actual:number,reference:number):'higher'|'same'|'lower' {
  return actual>reference?'higher':actual<reference?'lower':'same';
}
export function nextEndpoint(start:number,end:number,node:number,role:'source'|'destination'):[number,number] {
  if(role==='source') return node===end?[end,start]:[node,end];
  return node===start?[end,start]:[start,node];
}

export function nextScene(scene:Scene):Scene{return scenes[(scenes.indexOf(scene)+1)%scenes.length]}
