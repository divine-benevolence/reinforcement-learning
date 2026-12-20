/* ==========================================================================
   Reinforcement Learning — pure functions behind every lab, figure and scene.
   No DOM. Runs in the browser (window.RLC) and in Node (tools/test_labs.js),
   which checks these against the numbers quoted in the pages.
   ========================================================================== */
(function (root) {
  'use strict';
  var C = {};

  // ------------------------------------------------ deterministic random
  C.rng = function (seed) {             // mulberry32
    var a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0; var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  C.gauss = function (rnd) {
    var u = 0; while (u === 0) u = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
  };
  C.mean = function (a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return a.length ? s / a.length : 0; };
  C.std = function (a) { var m = C.mean(a), s = 0; for (var i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m); return a.length ? Math.sqrt(s / a.length) : 0; };
  C.argmax = function (a, rnd) {            // ties broken at random when rnd is given, else first
    var best = -Infinity, idx = [];
    for (var i = 0; i < a.length; i++) { if (a[i] > best + 1e-12) { best = a[i]; idx = [i]; } else if (Math.abs(a[i] - best) <= 1e-12) idx.push(i); }
    return rnd ? idx[Math.floor(rnd() * idx.length)] : idx[0];
  };
  C.softmax = function (z) { var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / s; }); };
  C.sigmoid = function (x) { return 1 / (1 + Math.exp(-x)); };
  // k >= 1: moving average over the last k points; 0 < k < 1: exponential moving average with factor k (bias-corrected)
  C.smooth = function (a, k) {
    var out = [], s = 0, q = [], i;
    if (k < 1) { var m = 0; for (i = 0; i < a.length; i++) { m = k * m + (1 - k) * a[i]; out.push(m / (1 - Math.pow(k, i + 1))); } return out; }
    for (i = 0; i < a.length; i++) { q.push(a[i]); s += a[i]; if (q.length > k) s -= q.shift(); out.push(s / q.length); }
    return out;
  };

  // ------------------------------------------------ Step 3: return and discount
  C.discountedReturn = function (rewards, gamma) { var g = 0; for (var i = rewards.length - 1; i >= 0; i--) g = rewards[i] + gamma * g; return g; };
  C.returnsToGo = function (rewards, gamma) { var out = new Array(rewards.length), g = 0; for (var i = rewards.length - 1; i >= 0; i--) { g = rewards[i] + gamma * g; out[i] = g; } return out; };
  C.horizon = function (gamma) { return gamma >= 1 ? Infinity : 1 / (1 - gamma); };

  // ------------------------------------------------ gridworlds (Steps 2, 4, 5, 8; the home page)
  // spec: { w, h, walls: [[x,y]], pits: [[x,y]], goals: [[x,y]], start: [x,y], slip, stepR, goalR, pitR }
  // Actions: 0 up, 1 right, 2 down, 3 left. Bumping a wall or the border leaves you where you were.
  // Rewards are received on ENTERING a cell; goals and pits are terminal (value 0).
  C.ACTIONS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
  C.ANAMES = ['up', 'right', 'down', 'left'];
  C.HOME_GRID = { w: 7, h: 5, walls: [[1, 1], [2, 1], [4, 1], [4, 2], [1, 3], [3, 4]], pits: [[5, 2]], goals: [[6, 0]], start: [0, 4], slip: 0, stepR: 0, goalR: 1, pitR: -1 };
  C.grid = function (spec) {
    var g = { w: spec.w, h: spec.h, n: spec.w * spec.h, slip: spec.slip || 0, stepR: spec.stepR || 0, goalR: spec.goalR == null ? 1 : spec.goalR, pitR: spec.pitR == null ? -1 : spec.pitR };
    g.kind = new Array(g.n).fill('');
    (spec.walls || []).forEach(function (c) { g.kind[c[1] * g.w + c[0]] = 'wall'; });
    (spec.pits || []).forEach(function (c) { g.kind[c[1] * g.w + c[0]] = 'pit'; });
    (spec.goals || []).forEach(function (c) { g.kind[c[1] * g.w + c[0]] = 'goal'; });
    g.start = spec.start[1] * g.w + spec.start[0];
    return g;
  };
  C.gridTerminal = function (g, s) { return g.kind[s] === 'goal' || g.kind[s] === 'pit'; };
  C.gridMove = function (g, s, a) {
    var x = s % g.w, y = Math.floor(s / g.w), d = C.ACTIONS[a], nx = x + d[0], ny = y + d[1];
    if (nx < 0 || ny < 0 || nx >= g.w || ny >= g.h) return s;
    var s2 = ny * g.w + nx; return g.kind[s2] === 'wall' ? s : s2;
  };
  C.gridReward = function (g, s2) { return g.kind[s2] === 'goal' ? g.goalR : g.kind[s2] === 'pit' ? g.pitR : g.stepR; };
  // The model: list of [prob, nextState, reward, done] for (s, a). Slip sends you sideways, half each way.
  C.gridModel = function (g, s, a) {
    var outs = [[1 - g.slip, a]];
    if (g.slip > 0) { outs.push([g.slip / 2, (a + 1) % 4]); outs.push([g.slip / 2, (a + 3) % 4]); }
    return outs.map(function (o) { var s2 = C.gridMove(g, s, o[1]); return [o[0], s2, C.gridReward(g, s2), C.gridTerminal(g, s2)]; });
  };
  C.gridStep = function (g, s, a, rnd) {
    var m = C.gridModel(g, s, a), u = rnd(), acc = 0;
    for (var i = 0; i < m.length; i++) { acc += m[i][0]; if (u < acc || i === m.length - 1) return { s2: m[i][1], r: m[i][2], done: m[i][3] }; }
  };
  C.qFromV = function (g, V, s, gamma) {
    return [0, 1, 2, 3].map(function (a) { return C.gridModel(g, s, a).reduce(function (q, o) { return q + o[0] * (o[2] + (o[3] ? 0 : gamma * V[o[1]])); }, 0); });
  };
  // Value iteration: returns the value table after `sweeps` sweeps (or to convergence), the greedy policy and the max change per sweep.
  C.valueIteration = function (g, gamma, sweeps, tol) {
    var V = new Array(g.n).fill(0), deltas = [], k;
    sweeps = sweeps == null ? 1000 : sweeps; tol = tol == null ? 1e-10 : tol;
    for (k = 0; k < sweeps; k++) {
      var nV = V.slice(), delta = 0;
      for (var s = 0; s < g.n; s++) {
        if (g.kind[s] === 'wall' || C.gridTerminal(g, s)) continue;
        nV[s] = Math.max.apply(null, C.qFromV(g, V, s, gamma));
        delta = Math.max(delta, Math.abs(nV[s] - V[s]));
      }
      V = nV; deltas.push(delta);
      if (delta < tol) break;
    }
    var pi = V.map(function (v, s) { return (g.kind[s] === 'wall' || C.gridTerminal(g, s)) ? -1 : C.argmax(C.qFromV(g, V, s, gamma)); });
    return { V: V, pi: pi, deltas: deltas, sweeps: deltas.length };
  };
  // Iterative policy evaluation for a fixed policy pi (array of actions or of probability rows).
  C.policyEvaluation = function (g, pi, gamma, tol) {
    var V = new Array(g.n).fill(0), it = 0; tol = tol || 1e-10;
    for (;;) {
      var delta = 0, nV = V.slice();
      for (var s = 0; s < g.n; s++) {
        if (g.kind[s] === 'wall' || C.gridTerminal(g, s)) continue;
        var q = C.qFromV(g, V, s, gamma), p = pi[s];
        nV[s] = Array.isArray(p) ? p.reduce(function (acc, w, a) { return acc + w * q[a]; }, 0) : q[p];
        delta = Math.max(delta, Math.abs(nV[s] - V[s]));
      }
      V = nV; it++;
      if (delta < tol || it > 10000) break;
    }
    return { V: V, iterations: it };
  };
  // A tabular Q-learning (or SARSA) agent that steps one transition at a time — used by the home hero and the lab.
  C.QAgent = function (g, opts, seed) {
    var o = Object.assign({ alpha: 0.5, gamma: 0.9, eps: 0.1, maxSteps: 200, method: 'q' }, opts || {});
    var rnd = C.rng(seed || 1), Q = [], s, a, t = 0, ep = 0, G = 0, disc = 1, returns = [], lens = [], path = [];
    for (var i = 0; i < g.n; i++) Q.push([0, 0, 0, 0]);
    function pick(st) { return rnd() < o.eps ? Math.floor(rnd() * 4) : C.argmax(Q[st], rnd); }
    function reset() { s = g.start; a = pick(s); t = 0; G = 0; disc = 1; path = [s]; }
    reset();
    var agent = {
      Q: Q, opts: o, returns: returns, lens: lens,
      state: function () { return s; }, path: function () { return path; }, episodes: function () { return ep; },
      step: function () {
        var r = C.gridStep(g, s, a, rnd), a2 = r.done ? 0 : pick(r.s2), target;
        if (r.done) target = r.r;
        else if (o.method === 'sarsa') target = r.r + o.gamma * Q[r.s2][a2];
        else target = r.r + o.gamma * Math.max.apply(null, Q[r.s2]);
        var td = target - Q[s][a];
        Q[s][a] += o.alpha * td;
        G += disc * r.r; disc *= o.gamma; t++;
        var ended = r.done || t >= o.maxSteps, info = { s: s, a: a, r: r.r, s2: r.s2, td: td, done: r.done, ended: ended };
        if (ended) { returns.push(G); lens.push(t); ep++; reset(); } else { s = r.s2; a = a2; path.push(s); }
        return info;
      },
      runEpisodes: function (n) { var target = ep + n, guard = 0; while (ep < target && guard++ < n * (o.maxSteps + 1)) agent.step(); return agent; },
      V: function () { return Q.map(function (q, st) { return (g.kind[st] === 'wall' || C.gridTerminal(g, st)) ? 0 : Math.max.apply(null, q); }); },
      greedy: function (st) { return C.argmax(Q[st]); }
    };
    return agent;
  };
  C.greedyPath = function (g, pi, maxLen) {
    var s = g.start, path = [s], seen = {}; maxLen = maxLen || g.n * 2;
    while (!C.gridTerminal(g, s) && path.length < maxLen && !seen[s]) { seen[s] = 1; s = C.gridMove(g, s, pi(s)); path.push(s); }
    return path;
  };

  // ------------------------------------------------ Step 6: the ten-armed bandit testbed
  // method: 'greedy' | 'egreedy' | 'ucb' | 'thompson'. Returns mean reward and % optimal action per step.
  C.banditRun = function (method, param, opts, seed) {
    var o = Object.assign({ k: 10, steps: 1000, runs: 200 }, opts || {}), rnd = C.rng(seed || 7);
    var avgR = new Array(o.steps).fill(0), opt = new Array(o.steps).fill(0);
    for (var run = 0; run < o.runs; run++) {
      var q = [], Qe = new Array(o.k).fill(0), N = new Array(o.k).fill(0), S = new Array(o.k).fill(0), i;
      for (i = 0; i < o.k; i++) q.push(C.gauss(rnd));
      var best = C.argmax(q);
      for (var t = 0; t < o.steps; t++) {
        var a;
        if (method === 'ucb') {
          a = -1; for (i = 0; i < o.k; i++) if (N[i] === 0) { a = i; break; }
          if (a < 0) a = C.argmax(Qe.map(function (v, j) { return v + param * Math.sqrt(Math.log(t + 1) / N[j]); }));
        } else if (method === 'thompson') {
          // Gaussian rewards with known unit variance, prior N(0, 1): posterior mean S/(N+1), variance 1/(N+1)
          a = C.argmax(N.map(function (n, j) { return S[j] / (n + 1) + C.gauss(rnd) / Math.sqrt(n + 1); }));
        } else {
          var eps = method === 'greedy' ? 0 : param;
          a = rnd() < eps ? Math.floor(rnd() * o.k) : C.argmax(Qe, rnd);
        }
        var r = q[a] + C.gauss(rnd);
        N[a]++; S[a] += r; Qe[a] += (r - Qe[a]) / N[a];
        avgR[t] += r / o.runs; if (a === best) opt[t] += 1 / o.runs;
      }
    }
    return { avgR: avgR, opt: opt };
  };

  // ------------------------------------------------ Step 7: the five-state random walk, MC versus TD(0)
  C.RW_TRUE = [1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6];
  C.randomWalk = function (method, alpha, episodes, runs, seed) {
    var rnd = C.rng(seed || 11), rms = new Array(episodes + 1).fill(0);
    function err(V) { var s = 0; for (var i = 0; i < 5; i++) s += (V[i] - C.RW_TRUE[i]) * (V[i] - C.RW_TRUE[i]); return Math.sqrt(s / 5); }
    for (var run = 0; run < runs; run++) {
      var V = [0.5, 0.5, 0.5, 0.5, 0.5];
      rms[0] += err(V) / runs;
      for (var ep = 1; ep <= episodes; ep++) {
        var s = 2, visited = [], z = 0;
        for (;;) {
          var s2 = rnd() < 0.5 ? s - 1 : s + 1, r = s2 === 5 ? 1 : 0, done = s2 < 0 || s2 > 4;
          if (method === 'td') V[s] += alpha * (r + (done ? 0 : V[s2]) - V[s]);
          else visited.push(s);
          if (done) { z = r; break; }
          s = s2;
        }
        if (method === 'mc') visited.forEach(function (st) { V[st] += alpha * (z - V[st]); });  // every-visit, undiscounted: G = final reward
        rms[ep] += err(V) / runs;
      }
    }
    return rms;
  };

  // ------------------------------------------------ Step 8 / Ch 6: cliff walking, SARSA versus Q-learning
  // 4 × 12 grid; start bottom-left, goal bottom-right, the cells between are the cliff (−100, back to start). −1 per step.
  C.cliffRun = function (method, opts, seed) {
    var o = Object.assign({ episodes: 500, runs: 50, alpha: 0.5, eps: 0.1, gamma: 1 }, opts || {}), rnd = C.rng(seed || 3);
    var W = 12, H = 4, start = 3 * W, goal = 3 * W + 11, sums = new Array(o.episodes).fill(0), lastQ = null;
    function move(s, a) { var x = s % W, y = Math.floor(s / W), d = C.ACTIONS[a], nx = Math.min(W - 1, Math.max(0, x + d[0])), ny = Math.min(H - 1, Math.max(0, y + d[1])); return ny * W + nx; }
    for (var run = 0; run < o.runs; run++) {
      var Q = []; for (var i = 0; i < W * H; i++) Q.push([0, 0, 0, 0]);
      var pick = function (s) { return rnd() < o.eps ? Math.floor(rnd() * 4) : C.argmax(Q[s], rnd); };
      for (var ep = 0; ep < o.episodes; ep++) {
        var s = start, a = pick(s), total = 0, guard = 0;
        while (s !== goal && guard++ < 10000) {
          var s2 = move(s, a), r = -1;
          if (s2 > start && s2 < goal) { r = -100; s2 = start; }
          var a2 = pick(s2);
          var target = s2 === goal ? r : r + o.gamma * (method === 'sarsa' ? Q[s2][a2] : Math.max.apply(null, Q[s2]));
          Q[s][a] += o.alpha * (target - Q[s][a]);
          total += r; s = s2; a = a2;
        }
        sums[ep] += total / o.runs;
      }
      lastQ = Q;
    }
    // greedy path of the last run's Q table
    // (for display: among actions that actually move, take the best one not already on the path)
    var path = [start], s = start, guard = 0, seen = {}; seen[start] = 1;
    while (s !== goal && guard++ < 60) {
      var order = [0, 1, 2, 3].sort(function (a, b) { return lastQ[s][b] - lastQ[s][a]; }), nx = s;
      for (var k = 0; k < 4; k++) { var c = move(s, order[k]); if (c !== s && !seen[c]) { nx = c; break; } }
      if (nx === s) break;
      s = nx; seen[s] = 1; path.push(s);
      if (s > start && s < goal) break;
    }
    return { sums: sums, path: path, W: W, H: H };
  };

  // ------------------------------------------------ Step 11: REINFORCE on a three-armed problem, with and without a baseline
  C.REINFORCE_ARMS = [4.6, 5.0, 5.4];       // every reward is positive: the classic case where a baseline matters
  C.reinforceRun = function (useBaseline, opts, seed) {
    var o = Object.assign({ steps: 300, runs: 200, lr: 0.05, noise: 1 }, opts || {}), rnd = C.rng(seed || 5);
    var pBest = new Array(o.steps).fill(0), k = C.REINFORCE_ARMS.length;
    for (var run = 0; run < o.runs; run++) {
      var th = new Array(k).fill(0), b = 0;
      for (var t = 0; t < o.steps; t++) {
        var p = C.softmax(th), u = rnd(), a = 0, acc = p[0];
        while (u > acc && a < k - 1) { a++; acc += p[a]; }
        var r = C.REINFORCE_ARMS[a] + o.noise * C.gauss(rnd), w = useBaseline ? r - b : r;
        for (var j = 0; j < k; j++) th[j] += o.lr * w * ((j === a ? 1 : 0) - p[j]);   // ∇ log softmax
        b += 0.1 * (r - b);
        pBest[t] += C.softmax(th)[k - 1] / o.runs;
      }
    }
    return pBest;
  };
  // Variance of the one-sample gradient estimate for θ_best at the uniform policy, with baseline b
  C.reinforceGradVar = function (b, noise) {
    var k = C.REINFORCE_ARMS.length, p = 1 / k, m = 0, m2 = 0;
    for (var a = 0; a < k; a++) {
      var g = (a === k - 1 ? 1 : 0) - p, mu = C.REINFORCE_ARMS[a] - b;
      m += p * mu * g; m2 += p * g * g * (mu * mu + noise * noise);
    }
    return { mean: m, variance: m2 - m * m };
  };

  // ------------------------------------------------ Step 12: generalized advantage estimation
  // rewards r_0..r_{T-1}; values V(s_0)..V(s_T) (the last one bootstraps; pass 0 if the episode ended); dones optional.
  C.gae = function (rewards, values, gamma, lam, dones) {
    var T = rewards.length, adv = new Array(T), last = 0, deltas = new Array(T);
    for (var t = T - 1; t >= 0; t--) {
      var nonterm = dones && dones[t] ? 0 : 1;
      deltas[t] = rewards[t] + gamma * values[t + 1] * nonterm - values[t];
      last = deltas[t] + gamma * lam * nonterm * last;
      adv[t] = last;
    }
    return { adv: adv, deltas: deltas, returns: adv.map(function (a, t) { return a + values[t]; }) };
  };

  // ------------------------------------------------ Step 13: PPO's clipped surrogate for one sample
  C.ppoClip = function (ratio, adv, eps) {
    var unclipped = ratio * adv, clipped = Math.min(Math.max(ratio, 1 - eps), 1 + eps) * adv, obj = Math.min(unclipped, clipped);
    var active = unclipped <= clipped;                       // which branch the min picked
    var grad = active ? adv : 0;                             // d obj / d ratio
    return { obj: obj, unclipped: unclipped, clipped: clipped, grad: grad, isClipped: !active };
  };

  // ------------------------------------------------ Step 15: domain randomization (a toy model)
  // A policy trained over a box of physics parameters works best inside the box and degrades with distance outside it;
  // wider boxes cost a little peak performance (the policy must be conservative). Parameters are on a 0–1 scale.
  C.drSuccess = function (box, real) {
    var dx = Math.max(0, box.lo[0] - real[0], real[0] - box.hi[0]), dy = Math.max(0, box.lo[1] - real[1], real[1] - box.hi[1]);
    var area = (box.hi[0] - box.lo[0]) * (box.hi[1] - box.lo[1]);
    var peak = 0.97 - 0.22 * area, d = Math.sqrt(dx * dx + dy * dy);
    return Math.max(0, peak * Math.exp(-(d * d) / (2 * 0.06 * 0.06)));
  };

  // ------------------------------------------------ Step 17: the KL-regularized optimum  π* ∝ π_ref · exp(r / β)
  C.klTilt = function (pref, r, beta) {
    var w = pref.map(function (p, i) { return Math.log(p) + r[i] / beta; }), pi = C.softmax(w);
    var kl = pi.reduce(function (s, p, i) { return s + (p > 0 ? p * Math.log(p / pref[i]) : 0); }, 0);
    var er = pi.reduce(function (s, p, i) { return s + p * r[i]; }, 0);
    return { pi: pi, kl: kl, reward: er, objective: er - beta * kl };
  };

  // ------------------------------------------------ Step 18: Bradley–Terry and the DPO loss
  C.btProb = function (rChosen, rRejected) { return C.sigmoid(rChosen - rRejected); };
  // logratio = log π_θ(y|x) − log π_ref(y|x) for the chosen (c) and rejected (r) responses
  C.dpoLoss = function (beta, logratioC, logratioR) {
    var z = beta * (logratioC - logratioR);
    return { margin: z, loss: -Math.log(C.sigmoid(z)), prob: C.sigmoid(z), gradScale: beta * (1 - C.sigmoid(z)) };
  };

  // ------------------------------------------------ Step 19: group-relative advantages
  // mode 'grpo' (mean and std of the group), 'drgrpo' (mean only), 'rloo' (mean of the other k − 1)
  C.groupAdvantages = function (rewards, mode) {
    var k = rewards.length, m = C.mean(rewards), sd = C.std(rewards), sum = rewards.reduce(function (a, b) { return a + b; }, 0);
    return rewards.map(function (r) {
      if (mode === 'rloo') return r - (sum - r) / (k - 1);
      if (mode === 'drgrpo') return r - m;
      return sd > 0 ? (r - m) / sd : 0;
    });
  };
  // Sample standard deviation version used by some implementations (torch.std is unbiased by default)
  C.groupAdvantagesUnbiased = function (rewards) {
    var k = rewards.length, m = C.mean(rewards), v = 0;
    rewards.forEach(function (r) { v += (r - m) * (r - m); });
    var sd = Math.sqrt(v / (k - 1));
    return rewards.map(function (r) { return sd > 0 ? (r - m) / (sd + 1e-4) : 0; });
  };

  // ------------------------------------------------ Chapter 17: sharpening versus reach (pass@k), loss aggregation
  // 1,000 questions spread evenly in log-odds from −7 (p ≈ 0.0009) to +3 (p ≈ 0.95) for the base model.
  // A model of RL's effect on each question: logit' = gain · logit + shift.
  C.PASSK_Z = (function () { var z = []; for (var i = 0; i < 1000; i++) z.push(-7 + 10 * i / 999); return z; })();
  C.passAtK = function (gain, shift, k) {
    var s = 0, z = C.PASSK_Z;
    for (var i = 0; i < z.length; i++) { var pr = C.sigmoid(gain * z[i] + shift); s += 1 - Math.pow(1 - pr, k); }
    return s / z.length;
  };
  C.passCross = function (gain, shift, kmax) {   // smallest k at which the base model overtakes, or null
    for (var k = 1; k <= (kmax || 4096); k++) if (C.passAtK(gain, shift, k) < C.passAtK(1, 0, k)) return k;
    return null;
  };
  // Per-token gradient weight of each answer under three ways of averaging the GRPO loss.
  C.aggWeights = function (lengths, adv, scheme, lmax) {
    var G = lengths.length, tot = lengths.reduce(function (a, b) { return a + b; }, 0);
    return adv.map(function (a, i) {
      if (scheme === 'sample') return a / (G * lengths[i]);
      if (scheme === 'token') return a / tot;
      return a / (G * (lmax || 1024));
    });
  };

  // Chapter 20: 1-D boxes sharing their left edge — IoU is the ratio of the widths
  C.iou1d = function (w, g) { return Math.min(w, g) / Math.max(w, g); };
  C.AMBIG_GT = [2, 6];

  // ------------------------------------------------ Step 20: an RL agent picks per-layer bit-widths (a toy HAQ)
  // Layers of a small CNN: parameter count (thousands) and a sensitivity (how much accuracy each lost bit costs).
  C.BIT_LAYERS = [
    { name: 'conv1', k: 1.7, s: 2.2 }, { name: 'block1', k: 74, s: 0.9 }, { name: 'block2', k: 230, s: 0.6 }, { name: 'block3', k: 920, s: 0.45 },
    { name: 'block4', k: 3700, s: 0.35 }, { name: 'block5', k: 4700, s: 0.5 }, { name: 'pool+fc', k: 513, s: 1.8 }
  ];
  C.BIT_CHOICES = [2, 3, 4, 5, 6, 8];
  // Accuracy lost by a layer at b bits: sensitivity x 6 x 2^(-1.5 (b-2)) points (2 bits = full hit, every extra bit cuts it ~2.8x).
  C.bitDrop = function (s, b) { return s * 6 * Math.pow(2, -1.5 * (b - 2)); };
  C.bitEval = function (bits, budgetBits) {
    var params = 0, size = 0, drop = 0;
    C.BIT_LAYERS.forEach(function (L, i) { params += L.k; size += L.k * bits[i]; drop += C.bitDrop(L.s, bits[i]); });
    var avg = size / params, acc = 76.1 - drop, over = Math.max(0, avg - budgetBits);
    return { acc: acc, avgBits: avg, sizeKB: size / 8, reward: acc - 20 * over, over: over > 0 };
  };
  // REINFORCE with a group baseline: each iteration samples a batch of bit-width configurations from per-layer softmax
  // policies, scores each, and normalises the rewards within the batch (the same trick GRPO uses on LLM answers).
  C.bitSearch = function (budgetBits, iters, seed, lr, batch) {
    var rnd = C.rng(seed || 9), L = C.BIT_LAYERS.length, K = C.BIT_CHOICES.length, th = [], hist = [], best = null, i, j, q;
    lr = lr || 0.5; batch = batch || 8;
    for (i = 0; i < L; i++) th.push(new Array(K).fill(0));
    for (var it = 0; it < iters; it++) {
      var S = [];
      for (q = 0; q < batch; q++) {
        var acts = [], bits = [];
        for (i = 0; i < L; i++) { var p = C.softmax(th[i]), u = rnd(), a = 0, acc = p[0]; while (u > acc && a < K - 1) { a++; acc += p[a]; } acts.push(a); bits.push(C.BIT_CHOICES[a]); }
        var ev = C.bitEval(bits, budgetBits);
        S.push({ acts: acts, ev: ev });
        if (!ev.over && (!best || ev.acc > best.acc)) best = { bits: bits.slice(), acc: ev.acc, avgBits: ev.avgBits, at: it };
      }
      var rs = S.map(function (x) { return x.ev.reward; }), m = C.mean(rs), sd = C.std(rs) + 1e-6;
      S.forEach(function (x) {
        var w = (x.ev.reward - m) / sd;
        for (i = 0; i < L; i++) { var pi = C.softmax(th[i]); for (j = 0; j < K; j++) th[i][j] += lr * w * ((j === x.acts[i] ? 1 : 0) - pi[j]) / batch; }
      });
      hist.push(m);
    }
    var greedy = th.map(function (t) { return C.BIT_CHOICES[C.argmax(t)]; });
    return { hist: hist, best: best, greedy: greedy, greedyEval: C.bitEval(greedy, budgetBits), probs: th.map(C.softmax) };
  };
  // Exhaustive optimum (6^7 = 279,936 configurations), for checking the search.
  C.bitOptimum = function (budgetBits) {
    var L = C.BIT_LAYERS.length, K = C.BIT_CHOICES.length, n = Math.pow(K, L), best = null;
    for (var c = 0; c < n; c++) {
      var x = c, bits = [];
      for (var i = 0; i < L; i++) { bits.push(C.BIT_CHOICES[x % K]); x = Math.floor(x / K); }
      var ev = C.bitEval(bits, budgetBits);
      if (!ev.over && (!best || ev.acc > best.acc)) best = { bits: bits, acc: ev.acc, avgBits: ev.avgBits };
    }
    return best;
  };

  // ------------------------------------------------ Step 21: seeds, IQM and bootstrap intervals
  C.iqm = function (xs) {
    var a = xs.slice().sort(function (p, q) { return p - q; }), n = a.length, lo = n / 4, hi = 3 * n / 4, s = 0, w = 0;
    for (var i = 0; i < n; i++) { var ov = Math.max(0, Math.min(i + 1, hi) - Math.max(i, lo)); s += ov * a[i]; w += ov; }   // fractional trimming
    return s / w;
  };
  C.median = function (xs) { var a = xs.slice().sort(function (p, q) { return p - q; }), n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; };
  C.bootstrapCI = function (xs, stat, B, seed) {
    var rnd = C.rng(seed || 17), vals = [];
    for (var b = 0; b < B; b++) { var s = []; for (var i = 0; i < xs.length; i++) s.push(xs[Math.floor(rnd() * xs.length)]); vals.push(stat(s)); }
    vals.sort(function (p, q) { return p - q; });
    return [vals[Math.floor(0.025 * B)], vals[Math.floor(0.975 * B) - 1]];
  };
  // Final scores of independent runs: most runs land near the algorithm's level, some collapse (a common RL failure).
  C.seedScores = function (level, n, seed) {
    var rnd = C.rng(seed), out = [];
    for (var i = 0; i < n; i++) out.push(rnd() < 0.18 ? 0.15 + 0.2 * rnd() : Math.min(1, Math.max(0, level + 0.07 * C.gauss(rnd))));
    return out;
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = C;
  else root.RLC = C;
})(this);
