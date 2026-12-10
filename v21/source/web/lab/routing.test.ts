import {test} from 'node:test';import assert from 'node:assert/strict';import {shortest} from './src/routing.ts';
test('intact chain has the expected shortest route',()=>assert.deepEqual(shortest({edges:[[1,2],[2,3],[3,4]]},1,4),[1,2,3,4]));
test('broken chain reports no path',()=>assert.deepEqual(shortest({edges:[[1,2],[3,4]]},1,4),[]));
test('broken ring finds alternate path',()=>assert.deepEqual(shortest({edges:[[1,4],[4,3],[3,2]]},1,2),[1,4,3,2]));
test('same source and destination is a zero-hop path',()=>assert.deepEqual(shortest({edges:[]},2,2),[2]));
