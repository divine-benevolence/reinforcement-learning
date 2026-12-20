#!/usr/bin/env node
/* Checks the arithmetic behind every lab, figure and the home-page gridworld against the numbers printed in the pages.
   Usage: node tools/test_labs.js */
'use strict';
const path = require('path');
const C = require(path.join(__dirname, '..', 'assets', 'js', 'rl-core.js'));
let pass = 0, fail = 0;
function ok(name, cond, detail) { if (cond) pass++; else { fail++; console.error('FAIL', name, detail === undefined ? '' : detail); } }
function near(name, v, want, tol) { ok(name, Math.abs(v - want) <= tol, `got ${v}, want ${want} ± ${tol}`); }
const avg = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// Step 3 — return and discount
near('G for rewards 0,0,0,1 at γ=0.9 is 0.729', C.discountedReturn([0, 0, 0, 1], 0.9), 0.729, 1e-9);
ok('returns-to-go 0.729, 0.81, 0.9, 1', JSON.stringify(C.returnsToGo([0, 0, 0, 1], 0.9).map((x) => +x.toFixed(3))) === '[0.729,0.81,0.9,1]');
near('effective horizon 1/(1-γ) at 0.9', C.horizon(0.9), 10, 1e-9);
near('effective horizon at 0.99', C.horizon(0.99), 100, 1e-6);

// Step 5 — value iteration on the home gridworld (7×5, goal top-right, shortest path 10 moves)
const g = C.grid(C.HOME_GRID);
const vi = C.valueIteration(g, 0.9);
near('V*(start) = 0.9^9 = 0.387', vi.V[g.start], Math.pow(0.9, 9), 1e-6);
ok('greedy path is 10 moves', C.greedyPath(g, (s) => vi.pi[s]).length - 1 === 10);
ok('value iteration converges in ≤ 12 sweeps', vi.sweeps <= 12, vi.sweeps);
{ const gs = C.grid(Object.assign({}, C.HOME_GRID, { slip: 0.2 })), vs = C.valueIteration(gs, 0.9);
  near('slippery floor (20%) lowers V*(start) to ≈ 0.30', vs.V[gs.start], 0.298, 0.005);
  const p = C.greedyPath(gs, (s) => vs.pi[s]).map((s) => s % gs.w + ',' + Math.floor(s / gs.w));
  ok('slippery floor: the policy takes the long way round, away from the pit', p.indexOf('5,1') < 0 && p.indexOf('0,0') >= 0, p.join(' ')); }

// Step 8 / home hero — Q-learning finds the 10-step path
{ const ag = C.QAgent(g, {}, 1).runEpisodes(300);
  near('Q-learning V(start) after 300 episodes ≈ V*', ag.V()[g.start], Math.pow(0.9, 9), 0.01);
  const gp = C.greedyPath(g, ag.greedy); ok('Q-learning greedy path is 10 moves', gp.length - 1 === 10, gp.length - 1); }

// Step 6 — bandits (10 arms, 1000 steps, 200 runs)
{ const res = {};
  [['greedy', 0], ['egreedy', 0.1], ['ucb', 2], ['thompson', 0]].forEach(([m, p]) => { const r = C.banditRun(m, p, { runs: 200 }, 7); res[m] = { r: avg(r.avgR.slice(-100)), o: avg(r.opt.slice(-100)) }; });
  ok('greedy gets stuck: optimal arm < 40% of the time', res.greedy.o < 0.4, res.greedy.o);
  ok('ε-greedy beats greedy on reward', res.egreedy.r > res.greedy.r + 0.25);
  ok('UCB beats ε-greedy on reward', res.ucb.r > res.egreedy.r);
  ok('Thompson picks the best arm > 90% of the time by step 1000', res.thompson.o > 0.9, res.thompson.o); }

// Step 7 — TD vs MC on the 5-state random walk
{ const td = C.randomWalk('td', 0.05, 100, 100, 11), mc = C.randomWalk('mc', 0.05, 100, 100, 11);
  ok('TD(0) error after 100 episodes < MC error', td[100] < mc[100], `${td[100]} vs ${mc[100]}`);
  near('TD(0) α=0.05 RMS ≈ 0.035', td[100], 0.035, 0.01); }

// Ch 6 — cliff walking: SARSA safe, Q-learning optimal-but-falls
{ const s = C.cliffRun('sarsa', {}, 3), q = C.cliffRun('q', {}, 3);
  ok('SARSA earns more per episode online than Q-learning', avg(s.sums.slice(-100)) > avg(q.sums.slice(-100)));
  ok('Q-learning learns the 13-move cliff-edge path', q.path.length - 1 === 13, q.path.length - 1);
  ok('SARSA learns a longer, safer path', s.path.length - 1 > 13, s.path.length - 1); }

// Step 11 — REINFORCE baseline
{ const nb = C.reinforceRun(false, {}, 5), wb = C.reinforceRun(true, {}, 5);
  ok('baseline learns faster (P(best) at step 300)', wb[299] > nb[299] + 0.15, `${wb[299]} vs ${nb[299]}`);
  const v0 = C.reinforceGradVar(0, 1), v5 = C.reinforceGradVar(5, 1);
  near('baseline does not change the mean gradient', v0.mean, v5.mean, 1e-12);
  ok('baseline of 5 cuts gradient variance > 20×', v0.variance / v5.variance > 20, v0.variance / v5.variance); }

// Step 12 — GAE
{ const a0 = C.gae([1, 1, 1], [0, 0, 0, 0], 0.9, 0, [0, 0, 1]).adv, a1 = C.gae([1, 1, 1], [0, 0, 0, 0], 0.9, 1, [0, 0, 1]).adv;
  ok('λ=0 gives one-step TD errors', JSON.stringify(a0) === '[1,1,1]');
  ok('λ=1 gives Monte Carlo returns minus V: 2.71, 1.9, 1', JSON.stringify(a1.map((x) => +x.toFixed(3))) === '[2.71,1.9,1]');
  const ex = C.gae([0, 0, 1], [0.5, 0.6, 0.8, 0], 0.99, 0.95, [0, 0, 1]).adv;
  ok('worked GAE example 0.451, 0.380, 0.200', JSON.stringify(ex.map((x) => +x.toFixed(3))) === '[0.451,0.38,0.2]', ex); }

// Step 13 — PPO clip
{ const a = C.ppoClip(1.5, 1, 0.2), b = C.ppoClip(0.5, 1, 0.2), c = C.ppoClip(0.5, -1, 0.2), d = C.ppoClip(1.1, 1, 0.2);
  ok('ratio 1.5, A>0: clipped to 1.2, no gradient', a.obj === 1.2 && a.grad === 0 && a.isClipped);
  ok('ratio 0.5, A>0: not clipped (pessimistic min keeps the gradient)', b.obj === 0.5 && b.grad === 1 && !b.isClipped);
  ok('ratio 0.5, A<0: clipped at 0.8, no gradient', c.obj === -0.8 && c.grad === 0 && c.isClipped);
  ok('ratio inside the band: ordinary gradient', d.grad === 1 && !d.isClipped); }

// Step 15 — domain randomization toy
{ const real = [0.3, 0.62], narrow = { lo: [0.45, 0.45], hi: [0.55, 0.55] }, wide = { lo: [0.15, 0.2], hi: [0.85, 0.8] };
  ok('narrow box fails on the real robot', C.drSuccess(narrow, real) < 0.05, C.drSuccess(narrow, real));
  near('wide box transfers (0.97 − 0.22 × 0.42)', C.drSuccess(wide, real), 0.8776, 1e-4);
  ok('narrow box is better inside its own box', C.drSuccess(narrow, [0.5, 0.5]) > C.drSuccess(wide, [0.5, 0.5])); }

// Step 17 — KL-regularized optimum
{ const t = C.klTilt([0.5, 0.3, 0.2], [0, 1, 0], 0.5);
  near('β=0.5 tilts the good answer from 0.30 to 0.76', t.pi[1], 0.760, 0.001);
  near('KL at β=0.5 ≈ 0.45 nats', t.kl, 0.450, 0.001);
  ok('smaller β moves further from the reference', C.klTilt([0.5, 0.3, 0.2], [0, 1, 0], 0.05).kl > t.kl); }

// Step 18 — Bradley–Terry and DPO
near('BT: reward gap 2 → 88% preference', C.btProb(2, 0), 0.8808, 1e-4);
near('DPO loss at the start is ln 2', C.dpoLoss(0.1, 0, 0).loss, Math.log(2), 1e-12);
{ const d = C.dpoLoss(0.1, 2, -3); near('DPO margin β(2−(−3)) = 0.5', d.margin, 0.5, 1e-12); near('DPO loss 0.474', d.loss, 0.4741, 1e-4); }

// Step 19 — group advantages for 3 correct answers out of 8
{ const r = [1, 0, 0, 1, 1, 0, 0, 0], a = C.groupAdvantages(r, 'grpo'), d = C.groupAdvantages(r, 'drgrpo'), l = C.groupAdvantages(r, 'rloo');
  near('GRPO advantage of a correct answer 1.291', a[0], 1.291, 0.001);
  near('GRPO advantage of a wrong answer −0.775', a[1], -0.775, 0.001);
  near('Dr. GRPO (no std) correct = 0.625', d[0], 0.625, 1e-9);
  near('RLOO correct = 1 − 2/7 = 0.714', l[0], 0.7143, 1e-4);
  ok('all-correct group gives zero advantage (no learning signal)', C.groupAdvantages([1, 1, 1, 1], 'grpo').every((x) => x === 0)); }

// Chapter 17 — sharpening versus reach; loss aggregation
near('base pass@1 0.305', C.passAtK(1, 0, 1), 0.305, 0.0005);
near('base pass@1024 0.975', C.passAtK(1, 0, 1024), 0.975, 0.0005);
near('sharpened (gain 2, shift +3) pass@1 0.450', C.passAtK(2, 3, 1), 0.450, 0.0005);
near('sharpened pass@1024 0.824', C.passAtK(2, 3, 1024), 0.824, 0.0005);
near('shifted (gain 1, shift +1) pass@64 0.857', C.passAtK(1, 1, 64), 0.857, 0.0005);
ok('sharpened model is overtaken by the base at k = 13', C.passCross(2, 3) === 13, C.passCross(2, 3));
ok('gain 1.5, shift +2 is overtaken at k = 34', C.passCross(1.5, 2) === 34, C.passCross(1.5, 2));
ok('a pure shift is never overtaken', C.passCross(1, 1, 2000) === null);
{ const L = [50, 500, 50, 500], A = [0.5, 0.5, -0.5, -0.5];
  near('sample-mean: short answer token weight 2.5e-3', C.aggWeights(L, A, 'sample')[0], 2.5e-3, 1e-12);
  near('sample-mean: long wrong answer token weight −2.5e-4', C.aggWeights(L, A, 'sample')[3], -2.5e-4, 1e-12);
  near('token-mean: every token 0.5/1100', C.aggWeights(L, A, 'token')[1], 0.5 / 1100, 1e-12);
  near('constant: 0.5/(4·1024)', C.aggWeights(L, A, 'const', 1024)[2], -0.5 / 4096, 1e-12); }

// Chapter 20 — ambiguous boxes: the L2 answer misses both annotations at IoU 0.7
near('IoU of width 4 vs 2 is 0.5', C.iou1d(4, 2), 0.5, 1e-12);
near('IoU of width 4 vs 6 is 0.667', C.iou1d(4, 6), 0.6667, 1e-4);
near('mean IoU of the L2 answer 0.583', (C.iou1d(4, 2) + C.iou1d(4, 6)) / 2, 0.5833, 1e-4);
near('mean IoU of the wide mode 0.667', (C.iou1d(6, 2) + C.iou1d(6, 6)) / 2, 0.6667, 1e-4);

// Step 20 — toy HAQ: RL bit-width search beats uniform 4-bit at the same budget
{ const opt = C.bitOptimum(4), u4 = C.bitEval([4, 4, 4, 4, 4, 4, 4], 4), r = C.bitSearch(4, 250, 9);
  near('uniform 4-bit accuracy 71.0', u4.acc, 71.0, 0.01);
  near('exhaustive optimum 74.7 at ≤ 4 bits average', opt.acc, 74.68, 0.01);
  ok('search lands within 0.2 points of the optimum', r.greedyEval.acc > opt.acc - 0.2 && !r.greedyEval.over, r.greedyEval);
  ok('search keeps the sensitive first and last layers at high precision', r.greedy[0] >= 6 && r.greedy[6] >= 6, r.greedy); }

// Step 21 — seeds, IQM, bootstrap
near('IQM of 1..8 = 4.5', C.iqm([1, 2, 3, 4, 5, 6, 7, 8]), 4.5, 1e-12);
{ const sc = C.seedScores(0.8, 10, 1);
  ok('IQM shrugs off collapsed seeds better than the mean', C.iqm(sc) > avg(sc));
  const ci = C.bootstrapCI(sc, C.mean, 2000, 3); ok('bootstrap CI brackets the mean', ci[0] < avg(sc) && avg(sc) < ci[1], ci); }

console.log(`${pass} checks passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
