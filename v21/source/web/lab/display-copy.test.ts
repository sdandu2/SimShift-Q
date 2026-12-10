import {test} from 'node:test';
import assert from 'node:assert/strict';
import {displayTitle} from './src/display-copy.ts';
test('forecast controls and model labels use title case',()=>{
 for(const [input,expected] of [['archived forecast playback','Archived Forecast Playback'],['model training seed','Model Training Seed'],['forecast origin (bin)','Forecast Origin (Bin)'],['adjacency-free guarded','Adjacency-Free Guarded'],['all topologies','All Topologies'],['in-range','In-Range'],['graph transformer guarded','Graph Transformer Guarded'],['point predictor','Point Predictor']])assert.equal(displayTitle(input),expected);
});
test('minor words and scientific notation are preserved',()=>{
 for(const [input,expected] of [['look into the next 25 ms','Look Into the Next 25 ms'],['intermediate · 8 dB','Intermediate · 8 dB'],['active-step MAE','Active-Step MAE'],['5% target FPR','5% Target FPR'],['from simulation to intelligence','From Simulation to Intelligence'],['PyTorch · LightGBM','PyTorch · LightGBM']])assert.equal(displayTitle(input),expected);
});
