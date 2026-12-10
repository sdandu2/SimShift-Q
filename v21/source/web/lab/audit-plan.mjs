// Quick is the everyday acceptance gate; full adds the other three viewport sizes and every screenshot.
export function auditPlan(full=false){return {viewports:full?[[1920,1080],[1366,768],[768,1024],[390,844],[320,640]]:[[1366,768],[390,844]],captureAll:full}}
export function auditTimeouts(full=false){return {action:full?20000:10000,ready:full?45000:25000,screenshot:full?20000:8000,budget:full?480000:180000}}
