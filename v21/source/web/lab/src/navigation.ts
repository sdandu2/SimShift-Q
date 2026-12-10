export const pages=['Overview','Research','Interactive Lab','About','Network atlas','Forecast lab','Model benchmark','Risk & uncertainty','Methodology','Research archive'] as const;
export type Page=typeof pages[number];
export const routes:Record<Page,string>={'Overview':'home','Research':'research','Interactive Lab':'lab','About':'about','Network atlas':'network','Forecast lab':'forecast','Model benchmark':'benchmarks','Risk & uncertainty':'risk','Methodology':'methodology','Research archive':'archive'};
export const navNames:Record<Page,string>={'Overview':'Home','Research':'Research','Interactive Lab':'Interactive Lab','About':'About','Network atlas':'Network','Forecast lab':'Forecasts','Model benchmark':'Benchmarks','Risk & uncertainty':'Risk','Methodology':'Methodology','Research archive':'Archive'};
export const primaryPages=['Overview','Research','Interactive Lab','About'] as const;
export function pageFromHash(hash:string):Page{return pages.find(p=>routes[p]===hash.replace(/^#\/?/,'').split('?')[0])??'Overview'}
export function navGroup(page:Page):Page{switch(page){case 'Network atlas':case 'Forecast lab':case 'Risk & uncertainty':return 'Interactive Lab';case 'Model benchmark':case 'Methodology':return 'Research';case 'Research archive':return 'About';default:return page}}

export const defaultForecastContext={cohort:'confirmation_topology_shift',topology:'all',physical:''};
export type ForecastContext=typeof defaultForecastContext;
export function forecastContextFromHash(hash:string):ForecastContext{const q=new URLSearchParams(hash.split('?')[1]??'');const c=q.get('cohort')??'',t=q.get('topology')??'',p=q.get('setting')??'';return {cohort:/^confirmation_(topology_shift|physical_shift|in_range)$/.test(c)?c:defaultForecastContext.cohort,topology:/^(all|chain[345]|diamond4|ring5|branch5|chorded_ring5|entirely_new|previously_examined)$/.test(t)?t:'all',physical:/^[a-zA-Z0-9_-]{1,80}$/.test(p)?p:''};}
export function routeHash(page:Page,context?:ForecastContext){const base='#/'+routes[page];if((page!=='Forecast lab'&&page!=='Risk & uncertainty')||!context)return base;const q=new URLSearchParams({cohort:context.cohort,topology:context.topology});if(context.physical)q.set('setting',context.physical);return base+'?'+q;}

// Ordinary lab entry is independent of the last lab's filters; explicit links preserve context.
export function labEntryContext(context?:ForecastContext):ForecastContext{return {...(context??defaultForecastContext)}}
export function updateLabContext(context:ForecastContext,patch:Partial<ForecastContext>):ForecastContext{return {...context,...patch,...(patch.cohort!==undefined&&patch.cohort!==context.cohort&&patch.topology===undefined?{topology:'all',physical:''}:{})}}
