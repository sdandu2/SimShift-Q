import {test} from 'node:test';import assert from 'node:assert/strict';import {nextScene,predictionDirection,nextEndpoint} from './src/story-model.ts';
test('automatic hero cycles through each form and wraps',()=>{assert.equal(nextScene('Field'),'Network');assert.equal(nextScene('Network'),'Forecast');assert.equal(nextScene('Forecast'),'Field')});
test('direct endpoint selection maintains two distinct endpoints',()=>{assert.deepEqual(nextEndpoint(1,3,2,'source'),[2,3]);assert.deepEqual(nextEndpoint(1,3,1,'destination'),[3,1]);assert.deepEqual(nextEndpoint(1,3,3,'source'),[3,1]);assert.deepEqual(nextEndpoint(1,3,4,'destination'),[1,4])});
test('forecast challenge uses actual value relative to persistence, including exact ties',()=>{assert.equal(predictionDirection(5,3),'higher');assert.equal(predictionDirection(1,3),'lower');assert.equal(predictionDirection(3,3),'same');assert.equal(predictionDirection(3.0001,3),'higher')});

