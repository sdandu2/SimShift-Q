import {test} from 'node:test';
import assert from 'node:assert/strict';
import {staticRequest} from './src/static-api.ts';
test('Pages transport uses safe paths, independent of query order',()=>{
 assert.deepEqual(staticRequest('/api/meta'),{file:'meta.json'});
 assert.deepEqual(staticRequest('/api/dashboard'),{file:'dashboard/confirmation_topology_shift/all/mean_over_seeds.json'});
 assert.deepEqual(staticRequest('/api/risk?model=adjacency_free&seed=43&topology=ring5'),{file:'risk/confirmation_topology_shift/ring5/43/adjacency_free.json'});
 assert.deepEqual(staticRequest('/api/forecast?origin=30&run=v17a_h000_sham_seed200000&seed=31'),{file:'forecast/31/v17a_h000_sham_seed200000.json',origin:'30'});
 assert.throws(()=>staticRequest('/api/forecast?run=../../bad&origin=16&seed=31'));
 assert.throws(()=>staticRequest('/api/unknown'));
});
