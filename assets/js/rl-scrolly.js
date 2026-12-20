/* ==========================================================================
   Reinforcement Learning — The Big Picture: a scroll-driven stage.
   <div class="scrolly"> holds a sticky .sc-stage and a column of
   <section class="sc-step" data-scene="N"> cards. As a card reaches the
   reading line, the stage draws scene N. The story: the loop, learning what
   is good, going deep, the two worlds (robots and training models), and the
   two jobs this guide prepares you for. Numbers on the stage come from
   rl-core.js — the same functions the pathway and the labs use.
   ========================================================================== */
(function () {
  'use strict';
  var root = document.querySelector('.scrolly');
  if (!root) return;
  var C = window.RLC;
  if (!C) return;

  // ------------------------------------------------------------ helpers
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function T(x, y, s, c) { return '<text x="' + x + '" y="' + y + '"' + (c ? ' class="' + c + '"' : '') + '>' + esc(s) + '</text>'; }
  function R(x, y, w, h, c, rx) { return '<rect x="' + x + '" y="' + y + '" width="' + Math.max(0, w) + '" height="' + Math.max(0, h) + '" rx="' + (rx == null ? 5 : rx) + '" class="' + (c || 'bx') + '"/>'; }
  function P(d, c) { return '<path d="' + d + '" class="' + (c || 'ln') + '"/>'; }
  function Cc(x, y, r, c) { return '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" class="' + (c || 'bx') + '"/>'; }
  function G(inner, d, extra) { return '<g class="in' + (extra ? ' ' + extra : '') + '" style="--d:' + (d || 0) + 's">' + inner + '</g>'; }
  function A(x1, y1, x2, y2, c) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = 7, ac = (c || '').indexOf('ac') !== -1;
    var h = 'M' + x2 + ' ' + y2 + ' L' + (x2 - s * Math.cos(a - .45)) + ' ' + (y2 - s * Math.sin(a - .45)) + ' L' + (x2 - s * Math.cos(a + .45)) + ' ' + (y2 - s * Math.sin(a + .45)) + 'Z';
    return '<path d="M' + x1 + ' ' + y1 + ' L' + x2 + ' ' + y2 + '" class="' + (c || 'ln') + '"/><path d="' + h + '" style="fill:' + (ac ? 'var(--acc)' : 'var(--ink-3)') + '"/>';
  }
  function poly(pts) { return pts.map(function (q, i) { return (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1); }).join(' '); }
  function dot(path, dur, begin, r) { return '<circle r="' + (r || 4) + '" class="tok"><animateMotion dur="' + dur + 's" begin="' + (begin || 0) + 's" repeatCount="indefinite" path="' + path + '"/></circle>'; }
  function box(x, y, w, h, title, sub, k) { return R(x, y, w, h, k || 'bx', 8) + T(x + w / 2, y + h / 2 - (sub ? 3 : -5), title, 'h mid') + (sub ? T(x + w / 2, y + h / 2 + 13, sub, 'sm mid') : ''); }
  // a small gridworld, drawn with optional values / arrows / agent
  var HG = C.grid(C.HOME_GRID), VI = C.valueIteration(HG, 0.9);
  function grid(x0, y0, cs, o) {
    o = o || {}; var s = '';
    for (var i = 0; i < HG.n; i++) {
      var x = x0 + (i % HG.w) * cs, y = y0 + Math.floor(i / HG.w) * cs, k = HG.kind[i], v = o.V ? o.V[i] : 0;
      s += '<rect x="' + (x + 1) + '" y="' + (y + 1) + '" width="' + (cs - 2) + '" height="' + (cs - 2) + '" rx="4" class="cell ' + k + (i === HG.start ? ' start' : '') + '"/>';
      if (k === '' && v) s += '<rect x="' + (x + 4) + '" y="' + (y + 4) + '" width="' + (cs - 8) + '" height="' + (cs - 8) + '" rx="3" style="fill:var(' + (v > 0 ? '--c3' : '--c5') + ');fill-opacity:' + Math.min(0.5, Math.abs(v) * 0.45 + 0.05).toFixed(2) + '"/>';
      if (o.nums && k === '') s += T(x + cs - 4, y + cs - 5, (v || 0).toFixed(2), 'sm end');
      if (k === 'goal') s += T(x + cs / 2, y + cs / 2 + 6, '★', 'big mid');
      if (k === 'pit') s += T(x + cs / 2, y + cs / 2 + 5, '−1', 'h mid');
      if (o.pi && k === '') { var a = o.pi(i); if (a >= 0) { var d = C.ACTIONS[a], cx = x + cs / 2, cy = y + cs / 2 - (o.nums ? 3 : 0), L = cs * 0.2; s += '<path class="parrow" d="M' + (cx - d[0] * L) + ' ' + (cy - d[1] * L) + ' L' + (cx + d[0] * L) + ' ' + (cy + d[1] * L) + '"/>' + Cc(cx + d[0] * L, cy + d[1] * L, 2.6, 'acf'); } }
    }
    if (o.trail) s += '<path class="trail" d="' + poly(o.trail.map(function (st) { return [x0 + (st % HG.w) * cs + cs / 2, y0 + Math.floor(st / HG.w) * cs + cs / 2]; })) + '"/>';
    if (o.agent != null) s += Cc(x0 + (o.agent % HG.w) * cs + cs / 2, y0 + Math.floor(o.agent / HG.w) * cs + cs / 2, cs * 0.2, 'agent');
    return s;
  }
  var BEST = C.greedyPath(HG, function (s) { return VI.pi[s]; });

  // ------------------------------------------------------------ scenes (640 × 420)
  var ACTS = ['The loop', 'Learning what is good', 'Going deep', 'Two worlds', 'Your two jobs'];
  var S = [];

  // ---------------- Act I: the loop
  S.push({ act: 0, title: 'A learner that is never told the right answer', scale: 'supervised learning vs RL', draw: function () {
    var s = '';
    s += G(R(20, 20, 290, 300, 'bk', 12) + T(165, 48, 'what you do every day', 'h mid') + box(50, 80, 90, 70, 'image', '', 'k1') + A(140, 115, 180, 115) + box(182, 90, 100, 50, 'CNN', 'predicts “dog”', 'k6') + box(182, 190, 100, 50, 'label: “cat”', 'the right answer', 'k2') + A(232, 188, 232, 142, 'ac') + T(165, 280, 'error tells you exactly what to fix', 'sm mid'), 0);
    s += G(R(330, 20, 290, 300, 'bk', 12) + T(475, 48, 'reinforcement learning', 'h mid acc') + box(360, 80, 100, 70, 'situation', '', 'k1') + A(460, 115, 490, 115) + box(492, 90, 110, 50, 'agent acts', 'turns left', 'k6') + box(492, 190, 110, 50, 'score: +3', 'no right answer', 'acb') + A(547, 188, 547, 142, 'ac') + T(475, 280, 'was turning right better? try it to find out', 'sm mid'), 0.6);
    s += G(T(320, 360, 'A label says what you should have done. A reward only grades what you did.', 'ui mid'), 1.4);
    s += G(T(320, 386, 'Everything hard about RL — and everything beautiful — follows from that one difference.', 'ui mid acc'), 2.0);
    return s;
  } });
  S.push({ act: 0, title: 'Act, see what happens, get a score, repeat', scale: 'the agent–environment loop', draw: function () {
    var s = '';
    s += G(box(40, 140, 160, 90, 'agent', 'the learner', 'k1'), 0) + G(box(440, 140, 160, 90, 'environment', 'everything else', 'k3'), 0.2);
    s += G(P('M200 160 C 290 80, 350 80, 440 160', 'ac') + T(320, 92, 'action', 'h mid acc'), 0.5);
    s += G(P('M440 210 C 350 290, 290 290, 200 210', 'ln') + T(320, 282, 'new situation + reward', 'h mid'), 0.8);
    s += dot('M200 160 C 290 80, 350 80, 440 160 L440 210 C 350 290, 290 290, 200 210 Z', 3.2, 1, 6);
    s += G(T(320, 340, 'robot: torques → physics → new joint angles, +0.1 for moving forward', 'sm mid'), 1.3);
    s += G(T(320, 360, 'game: joystick → emulator → next frame, +1 for each brick', 'sm mid'), 1.6);
    s += G(T(320, 380, 'LLM: next token → (the prompt + tokens so far) → a score when the answer ends', 'sm mid acc'), 1.9);
    return s;
  } });
  S.push({ act: 0, title: 'A state, an action, a reward — again and again: an episode', scale: 'states · episodes · the MDP', draw: function () {
    var s = '', seq = [['S₀', 'k1'], ['A₀', 'k6'], ['R₁', 'acb'], ['S₁', 'k1'], ['A₁', 'k6'], ['R₂', 'acb'], ['S₂', 'k1'], ['…', 'bx'], ['S_T', 'k3']], x = 24;
    seq.forEach(function (q, i) { var w = q[0] === '…' ? 32 : 54, lab = q[0] === 'S_T' ? '<text x="' + (x + w / 2) + '" y="67" class="h mid">S<tspan baseline-shift="sub" font-size="72%">T</tspan></text>' : T(x + w / 2, 67, q[0], 'h mid'); s += G(R(x, 40, w, 44, q[1], 8) + lab, i * 0.12); if (i < seq.length - 1) s += G(A(x + w + 2, 62, x + w + 12, 62), i * 0.12); x += w + 15; });
    s += G(grid(150, 120, 48, { trail: BEST.slice(0, 7), agent: BEST[6] }), 1.2);
    s += G(T(320, 384, 'the state should hold everything that matters for what comes next (the Markov property)', 'sm mid'), 1.8);
    s += G(T(320, 404, 'states + actions + transition probabilities + rewards = a Markov decision process (MDP)', 'sm mid acc'), 2.2);
    return s;
  } });
  S.push({ act: 0, title: 'What the agent wants: the most reward over time — the return', scale: 'return · discount γ', draw: function () {
    var s = '', g = 0.9, rs = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    s += G(T(320, 36, 'G = R₁ + γR₂ + γ²R₃ + …    (γ = 0.9)', 'code mid'), 0);
    for (var k = 0; k < 10; k++) { var h = Math.pow(g, k) * 180; s += G(R(60 + k * 54, 260 - h, 40, h, k === 9 ? 'acb' : 'k1', 3) + T(80 + k * 54, 278, 'γ^' + k, 'sm mid'), 0.2 + k * 0.08); }
    s += G(T(60 + 9 * 54 + 20, 260 - Math.pow(g, 9) * 180 - 8, '0.39', 'h mid acc'), 1.2);
    s += G(T(320, 320, 'A reward k steps away counts γᵏ. The ★ is 10 moves from the start, so reaching it is worth', 'ui mid'), 1.4);
    s += G(T(320, 344, '0.9⁹ ≈ ' + C.discountedReturn(rs, g).toFixed(3) + ' today. Sooner is better; never is worth nothing.', 'ui mid'), 1.6);
    s += G(T(320, 380, 'The catch: the reward for a good move may arrive many steps later (credit assignment).', 'ui mid acc'), 2.0);
    return s;
  } });
  S.push({ act: 0, title: 'A policy is the agent’s rule for acting', scale: 'policy π(a | s)', draw: function () {
    var s = '', rnd = C.rng(3);
    s += G(T(165, 30, 'a random policy', 'h mid') + grid(10, 46, 44, { pi: function () { return Math.floor(rnd() * 4); } }), 0);
    s += G(T(480, 30, 'a good policy', 'h mid acc') + grid(326, 46, 44, { pi: function (i) { return VI.pi[i]; }, trail: BEST }), 0.6);
    s += G(T(320, 300, 'π maps each situation to an action (or to probabilities over actions).', 'ui mid'), 1.2);
    s += G(T(320, 324, 'For a robot it is a network outputting torques; for an LLM it is the model itself.', 'ui mid'), 1.5);
    s += G(T(320, 360, 'Goal of RL: find the policy with the highest expected return.', 'h mid acc'), 1.9);
    return s;
  } });

  // ---------------- Act II: learning what is good
  S.push({ act: 1, title: 'Values: how good is it to be here?', scale: 'V(s) · Q(s, a) · advantage', draw: function () {
    var s = '';
    s += G(grid(30, 40, 56, { V: VI.V, nums: true }), 0);
    s += G(T(440, 70, 'V(s): expected return', 'h') + T(440, 88, 'from square s', 'sm'), 0.6);
    s += G(T(440, 130, 'Q(s, a): expected return', 'h') + T(440, 148, 'if you take action a first', 'sm'), 0.9);
    s += G(T(440, 190, 'advantage A = Q − V:', 'h acc') + T(440, 208, 'how much better than usual', 'sm') + T(440, 224, 'is this action?', 'sm'), 1.2);
    s += G(T(320, 340, 'If you know the values, acting well is easy: always step towards the greener square.', 'ui mid'), 1.6);
    s += G(T(320, 364, 'So most of RL is about estimating values — or the policy directly, as you will see.', 'ui mid'), 1.9);
    return s;
  } });
  S.push({ act: 1, title: 'The Bellman equation: value flows backwards', scale: 'dynamic programming · value iteration', draw: function () {
    return G(T(320, 30, 'V(s) ← max over a of  [ r + γ · V(next square) ]', 'code mid'), 0) + '<g class="vi-grid">' + grid(124, 50, 56, { V: new Array(HG.n).fill(0), nums: true }) + '</g>' + G(T(320, 356, 'Repeat for every square: each sweep, the news of the ★ travels one square further.', 'ui mid'), 0.6) + T(320, 380, 'sweep 0', 'h mid acc vi-k');
  }, run: function (svg) {
    var k = 0, g = svg.querySelector('.vi-grid'), lab = svg.querySelector('.vi-k');
    var id = setInterval(function () { k = k >= 12 ? 0 : k + 1; var v = C.valueIteration(HG, 0.9, k); g.innerHTML = grid(124, 50, 56, { V: v.V, nums: true, pi: k ? function (i) { return v.V[i] ? v.pi[i] : -1; } : null }); lab.textContent = 'sweep ' + k + (k >= 10 ? ' · converged: V(start) = 0.9⁹ = ' + v.V[HG.start].toFixed(3) : ''); }, 900);
    return function () { clearInterval(id); };
  } });
  S.push({ act: 1, title: 'Explore or exploit?', scale: 'bandits · ε-greedy · UCB', draw: function () {
    var s = '', q = [0.3, 0.55, 0.2, 0.8, 0.45], n = [40, 12, 3, 2, 9];
    q.forEach(function (v, i) {
      var x = 50 + i * 115;
      s += G(R(x, 60, 80, 120, 'k1', 10) + Cc(x + 40, 92, 18, 'bx') + T(x + 40, 98, ['?', '?', '?', '?', '?'][i], 'big mid') + R(x + 10, 130, 60, 14, 'bk', 4) + T(x + 40, 200, 'pulled ' + n[i] + '×', 'sm mid'), i * 0.12);
      s += G(T(x + 40, 222, 'true payout ' + v.toFixed(2), 'sm mid' + (i === 3 ? ' acc' : '')), 1.2 + i * 0.1);
    });
    s += G(T(320, 270, 'You have pulled machine 1 forty times because it paid well early.', 'ui mid'), 1.8);
    s += G(T(320, 294, 'Machine 4 is actually the best — you just haven’t tried it enough to know.', 'ui mid'), 2.1);
    s += G(T(320, 334, 'Exploit what you know, or explore to learn more? Every RL agent must balance both.', 'h mid acc'), 2.5);
    return s;
  } });
  S.push({ act: 1, title: 'Learn from experience, as it happens', scale: 'Monte Carlo · temporal difference', draw: function () {
    var D = [['leave', 30], ['car, rain', 40], ['highway', 35], ['truck', 40], ['street', 43], ['home', 43]], s = '';
    var x = function (i) { return 70 + i * 100; }, y = function (v) { return 300 - (v - 25) * 10; };
    s += G(P('M50 ' + y(25) + ' H600', 'axis') + T(46, y(30) + 4, '30', 'sm end') + T(46, y(40) + 4, '40', 'sm end') + T(30, 40, 'predicted minutes to get home + minutes so far', 'sm'), 0);
    s += G('<path class="curve2" d="' + poly(D.map(function (d, i) { return [x(i), y(d[1])]; })) + '"/>' + D.map(function (d, i) { return Cc(x(i), y(d[1]), 5, 'k1') + T(x(i), 330, d[0], 'sm mid'); }).join(''), 0.3);
    for (var i = 0; i < 5; i++) if (D[i + 1][1] !== D[i][1]) s += G(A(x(i), y(D[i][1]) + (D[i + 1][1] > D[i][1] ? -8 : 8), x(i), y(D[i + 1][1]), 'ac'), 1 + i * 0.25);
    s += G(T(320, 370, 'Temporal-difference learning: correct each guess towards the next guess, immediately.', 'ui mid'), 2.4);
    s += G(T(320, 394, 'No need to wait until you are home, and no need for a model of traffic.', 'ui mid acc'), 2.8);
    return s;
  } });
  S.push({ act: 1, title: 'Q-learning: a table of action scores, learned by trial and error', scale: 'tabular Q-learning, running live', draw: function () {
    return '<g class="ql-grid">' + grid(40, 24, 52, {}) + '</g>' + T(532, 70, 'episodes', 'sm mid') + T(532, 98, '0', 'big mid ql-ep') + T(532, 150, 'V(start)', 'sm mid') + T(532, 178, '0.000', 'big mid ql-v') + T(532, 226, 'best possible: 0.387', 'sm mid') + T(222, 310, 'Q(s,a) ← Q(s,a) + α·[ r + γ·max Q(s′,·) − Q(s,a) ]', 'sm mid') + G(T(320, 356, 'No model, no labels: just a table, nudged after every single move.', 'ui mid'), 0.4) + G(T(320, 380, 'Watch value leak backwards from the ★ along the paths the agent happens to take.', 'ui mid acc'), 0.8);
  }, run: function (svg) {
    var ag = C.QAgent(HG, { eps: 0.15 }, 7), g = svg.querySelector('.ql-grid'), ep = svg.querySelector('.ql-ep'), vv = svg.querySelector('.ql-v');
    var id = setInterval(function () { var n = ag.episodes() < 25 ? 14 : 3; for (var k = 0; k < n; k++) ag.step(); if (ag.episodes() > 120) ag = C.QAgent(HG, { eps: 0.15 }, 7); var V = ag.V(); g.innerHTML = grid(40, 24, 52, { V: V, trail: ag.path(), agent: ag.state(), pi: function (i) { return ag.Q[i].some(function (q) { return q; }) ? C.argmax(ag.Q[i]) : -1; } }); ep.textContent = ag.episodes(); vv.textContent = V[HG.start].toFixed(3); }, 60);
    return function () { clearInterval(id); };
  } });

  // ---------------- Act III: going deep
  S.push({ act: 2, title: 'Too many states for a table: use a network', scale: 'function approximation', draw: function () {
    var s = '';
    s += G(T(160, 40, '7 × 5 gridworld', 'h mid') + T(160, 58, '35 states: a table is fine', 'sm mid') + grid(40, 70, 34, { V: VI.V }), 0);
    s += G(T(480, 40, 'an Atari screen', 'h mid') + T(480, 58, '84 × 84 × 4 pixels, 256 levels each', 'sm mid') + R(390, 70, 180, 170, 'bk', 6), 0.6);
    // a stack of four frames; the front one as pixels: bricks, a ball, a paddle and sensor noise
    for (var f = 3; f >= 1; f--) s += G(R(402 + f * 6, 96 - f * 6, 140, 140, 'k1', 2), 0.7 + (3 - f) * 0.06);
    var px = '';
    for (var r = 0; r < 14; r++) for (var c = 0; c < 14; c++) {
      var col = '--ink', op = 0.04 + ((r * 7 + c * 13 + r * c * 3) % 9) * 0.012;
      if (r >= 2 && r <= 4) { col = ['--c5', '--c4', '--c3'][r - 2]; op = 0.6; }
      else if (r === 12 && c >= 5 && c <= 8) { col = '--acc'; op = 0.9; }
      else if (r === 8 && c === 9) { op = 0.85; }
      px += '<rect x="' + (402 + c * 10) + '" y="' + (96 + r * 10) + '" width="10" height="10" style="fill:var(' + col + ');fill-opacity:' + op.toFixed(2) + '"/>';
    }
    s += G(R(400, 94, 144, 144, 'bx', 2) + px, 0.9);
    s += G(T(320, 290, 'More possible screens than atoms in the universe — you will never see the same one twice.', 'ui mid'), 1.2);
    s += G(T(320, 314, 'So replace the table with a function Q(s, a; w): a neural network that generalises.', 'ui mid'), 1.5);
    s += G(T(320, 350, 'Price: the network chases a target it is itself producing. It can blow up (the deadly triad).', 'ui mid acc'), 1.9);
    return s;
  } });
  S.push({ act: 2, title: 'DQN: a CNN learns to play Atari from pixels', scale: 'Mnih et al., 2015 · 49 games', draw: function () {
    var L = [['4×84×84', 'frames', 'k1', 90], ['32×20×20', 'conv 8×8/4', 'k6', 76], ['64×9×9', 'conv 4×4/2', 'k6', 64], ['64×7×7', 'conv 3×3/1', 'k6', 54], ['512', 'fc', 'k2', 90], ['18', 'Q-values', 'k3', 46]], s = '';
    L.forEach(function (l, i) { var x = 20 + i * 104; s += G(R(x, 130 - l[3] / 2, 86, l[3], l[2], 6) + T(x + 43, 134, l[0], 'h mid') + T(x + 43, 200, l[1], 'sm mid'), i * 0.15); if (i < 5) s += G(A(x + 87, 130, x + 101, 130), i * 0.15); });
    s += G(box(60, 240, 200, 56, 'replay buffer', '1M past steps, sampled at random', 'k2'), 1.2) + G(box(380, 240, 200, 56, 'target network', 'a frozen copy computes the targets', 'k1'), 1.5);
    s += G(T(320, 340, 'A convolutional network you would recognise — 1.7 M parameters, no pooling —', 'ui mid'), 1.9);
    s += G(T(320, 364, 'plus two tricks that keep the moving target from shaking learning apart.', 'ui mid acc'), 2.2);
    return s;
  } });
  S.push({ act: 2, title: 'Policy gradients: improve the policy directly', scale: 'REINFORCE · baseline', draw: function () {
    var s = '', before = [0.3, 0.4, 0.3], G0 = [2, 9, 5], b = 16 / 3, after = C.softmax(before.map(function (p, i) { return Math.log(p) + 0.12 * (G0[i] - b); })), nm = ['left', 'stay', 'right'];
    nm.forEach(function (n, i) {
      var y = 60 + i * 70;
      s += G(T(40, y + 22, n, 'h') + R(110, y, 200 * before[i], 34, 'k1', 4) + T(116 + 200 * before[i], y + 22, Math.round(before[i] * 100) + '%', 'sm'), i * 0.15);
      s += G(T(380, y + 22, 'return ' + G0[i], 'sm') + A(450, y + 17, 474, y + 17, G0[i] > b ? 'ac' : 'ln') + R(480, y, 125 * after[i] / 0.6, 34, G0[i] > b ? 'k3' : 'k5', 4) + T(486 + 125 * after[i] / 0.6, y + 22, Math.round(after[i] * 100) + '%', 'sm'), 0.8 + i * 0.2);
    });
    s += G(T(320, 300, 'Try actions, see the returns, and make better-than-average actions more likely.', 'ui mid'), 1.6);
    s += G(T(320, 324, '∇J ≈ Σ ∇log π(a|s) · (return − baseline)', 'code mid'), 1.9);
    s += G(T(320, 360, 'Works for any action space — and it is exactly how an LLM is trained with RL.', 'ui mid acc'), 2.3);
    return s;
  } });
  S.push({ act: 2, title: 'Actor-critic: one head acts, one head judges', scale: 'actor-critic · advantage · GAE', draw: function () {
    var s = '';
    s += G(box(30, 150, 120, 70, 'observation', '', 'k1'), 0) + G(box(190, 140, 130, 90, 'shared encoder', 'CNN / MLP', 'k6'), 0.2);
    s += G(box(380, 60, 150, 70, 'actor', 'π(a|s): what to do', 'k3') + A(320, 165, 378, 100), 0.5);
    s += G(box(380, 240, 150, 70, 'critic', 'V(s): how good is this?', 'k2') + A(320, 205, 378, 270), 0.7);
    s += G(A(150, 185, 188, 185), 0.2);
    s += G(P('M530 275 C 620 230, 620 140, 530 100', 'ac') + T(588, 190, 'advantage', 'sm end acc'), 1.1);
    s += G(T(320, 360, 'The critic’s estimate replaces the noisy full return as the baseline.', 'ui mid'), 1.5);
    s += G(T(320, 384, 'GAE blends one-step and many-step estimates with a single knob, λ.', 'ui mid acc'), 1.8);
    return s;
  } });
  S.push({ act: 2, title: 'PPO: small, safe steps', scale: 'Schulman et al., 2017 · the workhorse', draw: function () {
    var s = '', x = function (r) { return 80 + (r - 0.3) * 300; }, y = function (v) { return 200 - v * 80; }, pts = [], un = [];
    for (var i = 0; i <= 140; i++) { var r = 0.3 + i / 100; pts.push([x(r), y(C.ppoClip(r, 1, 0.2).obj)]); un.push([x(r), y(r)]); }
    s += G(R(x(0.8), 50, x(1.2) - x(0.8), 200, 'bk', 0) + P('M80 50 V250 H520', 'axis') + T(x(1), 270, 'ratio π_new / π_old = 1', 'sm mid'), 0);
    s += G('<path class="curve2 dash" d="' + poly(un) + '"/>', 0.4) + G('<path class="curve" style="stroke-width:3.5" d="' + poly(pts) + '"/>', 0.8);
    s += G(T(x(1.5), y(1.2) + 24, 'flat: stop pushing', 'sm mid acc'), 1.2);
    s += G(T(320, 320, 'Reuse each batch of experience for several gradient steps — but clip the objective', 'ui mid'), 1.5);
    s += G(T(320, 344, 'so the new policy cannot wander far from the one that collected the data.', 'ui mid'), 1.7);
    s += G(T(320, 380, 'PPO trains legged robots, game agents and — with a KL leash — ChatGPT-style models.', 'ui mid acc'), 2.1);
    return s;
  } });

  // ---------------- Act IV: two worlds
  S.push({ act: 3, title: 'World 1 · robots: actions are continuous', scale: 'Gaussian policies · SAC · TD3', draw: function () {
    var s = '', pts = [], pts2 = [];
    for (var i = 0; i <= 160; i++) { var a = -1 + i / 80; pts.push([120 + i * 2.5, 230 - 120 * Math.exp(-Math.pow(a - 0.3, 2) / (2 * 0.04))]); pts2.push([120 + i * 2.5, 230 - 60 * Math.exp(-Math.pow(a - 0.1, 2) / (2 * 0.2))]); }
    s += G(P('M110 230 H530', 'axis') + T(120, 250, '−1', 'sm mid') + T(520, 250, '+1', 'sm mid') + T(320, 250, 'motor torque', 'sm mid'), 0);
    s += G('<path class="curve" d="' + poly(pts) + '"/>' + T(340, 100, 'PPO: N(μ(s), σ²)', 'sm acc'), 0.4) + G('<path class="curve3" d="' + poly(pts2) + '"/>' + T(160, 170, 'SAC: kept wide on purpose', 'sm t3'), 0.8);
    s += G(T(320, 300, 'A joint torque can be any number in a range, so the policy outputs a distribution’s', 'ui mid'), 1.2);
    s += G(T(320, 324, 'parameters. Off-policy methods (SAC, TD3) reuse data — vital when the robot is real.', 'ui mid'), 1.4);
    s += G(T(320, 360, 'Rewards are dense and hand-designed: +forward speed, −energy, −falling.', 'ui mid acc'), 1.8);
    return s;
  } });
  S.push({ act: 3, title: 'Robots learn in simulation, then cross the reality gap', scale: 'GPU sim · domain randomization', draw: function () {
    var s = '', rnd = C.rng(12);
    s += G(R(40, 40, 260, 260, 'bk', 10) + T(170, 30, 'thousands of randomised simulators', 'sm mid'), 0);
    for (var i = 0; i < 80; i++) s += G(Cc(60 + rnd() * 220, 60 + rnd() * 220, 4, 'f2'), 0.2 + i * 0.01);
    s += G(T(240, 132, '★', 'big mid acc') + T(240, 150, 'reality', 'sm mid acc'), 1.2);
    s += G(box(360, 70, 240, 60, 'train with PPO', 'years of experience in hours', 'k6') + A(300, 170, 358, 100), 1.4);
    s += G(box(360, 200, 240, 60, 'deploy on the real robot', 'no extra training', 'k3') + A(480, 130, 480, 198, 'ac'), 1.7);
    s += G(T(320, 350, 'Randomise friction, mass, delays and terrain so reality is just one more variation.', 'ui mid'), 2.0);
    s += G(T(320, 374, 'Then distil the policy so it needs only the sensors a real robot has.', 'ui mid acc'), 2.3);
    return s;
  } });
  S.push({ act: 3, title: 'Learning without trial and error: models and demonstrations', scale: 'model-based · imitation · offline', draw: function () {
    var s = '';
    function q(x, y, k, t1, t2, d) { return G(R(x, y, 270, 120, k, 10) + T(x + 135, y + 40, t1, 'h mid') + T(x + 135, y + 64, t2, 'sm mid'), d); }
    s += q(40, 30, 'k6', 'online RL', 'trial and error with a reward', 0) + q(330, 30, 'k2', 'world model', 'learn the physics, practise in imagination', 0.4);
    s += q(40, 170, 'k3', 'imitation', 'copy demonstrations (behaviour cloning)', 0.8) + q(330, 170, 'k1', 'offline RL', 'learn from a fixed log, no new trials', 1.2);
    s += G(T(320, 340, 'Real-world trials are slow, costly and sometimes dangerous, so robotics borrows', 'ui mid'), 1.6);
    s += G(T(320, 364, 'every other source of data it can. Hold on to “behaviour cloning” — it reappears in a moment as SFT.', 'ui mid acc'), 1.9);
    return s;
  } });
  S.push({ act: 3, title: 'World 2 · training models: the LLM is the policy', scale: 'pretraining → SFT → RL', draw: function () {
    var s = '', st = [['pretraining', 'next-token prediction', 'k1'], ['SFT', 'imitate good answers', 'k2'], ['preferences', 'RLHF / DPO', 'k6'], ['verifiable RL', 'GRPO on checkable tasks', 'k3']];
    st.forEach(function (q, i) { var x = 20 + i * 156; s += G(box(x, 40, 140, 70, q[0], q[1], q[2]), i * 0.25); if (i < 3) s += G(A(x + 141, 75, x + 154, 75), i * 0.25); });
    s += G(P('M332 128 H616', 'ac') + T(474, 146, 'reinforcement learning', 'sm mid acc'), 1.1);
    var toks = ['The', '␣answer', '␣is', '␣42', '⟨eos⟩'], x = 120;
    s += G(R(20, 190, 90, 40, 'k1', 6) + T(65, 215, 'prompt', 'sm mid'), 1.4);
    toks.forEach(function (tk, i) { s += G(R(x, 190, 82, 40, 'k6', 6) + T(x + 41, 215, tk, 'sm mid'), 1.6 + i * 0.15); x += 90; });
    s += G(T(320, 260, 'state = prompt + tokens so far · action = next token · reward = one score at the end', 'sm mid'), 2.4);
    s += G(T(320, 320, 'Same loop, same mathematics. The environment is a prompt and a grader;', 'ui mid'), 2.7);
    s += G(T(320, 344, 'the hard parts are a reward that arrives only at the end — and a reward that can be fooled.', 'ui mid acc'), 3.0);
    return s;
  } });
  S.push({ act: 3, title: 'Preferences become rewards: RLHF and DPO', scale: 'Bradley–Terry · KL penalty', draw: function () {
    var s = '';
    s += G(box(30, 40, 180, 60, 'answer A ≻ answer B', 'a person’s preference', 'k2'), 0);
    s += G(box(250, 40, 160, 60, 'reward model', 'learns a score', 'k6') + A(210, 70, 248, 70), 0.4);
    s += G(box(450, 40, 160, 60, 'PPO', 'reward − β·KL', 'k3') + A(410, 70, 448, 70), 0.8);
    s += G(T(320, 130, 'RLHF (InstructGPT, 2022): three models, an RL loop', 'sm mid'), 1.0);
    s += G(box(130, 170, 180, 60, 'answer A ≻ answer B', '', 'k2') + A(310, 200, 348, 200, 'ac') + box(350, 170, 160, 60, 'DPO loss', 'a classification loss', 'acb'), 1.4);
    s += G(T(320, 256, 'DPO (2023): the same optimum, no reward model and no sampling', 'sm mid'), 1.8);
    s += G(T(320, 316, 'The KL term keeps the model near its starting point, so it cannot drift into text', 'ui mid'), 2.1);
    s += G(T(320, 340, 'the reward model never learned to judge. Optimise a proxy too hard and it is hacked.', 'ui mid acc'), 2.4);
    return s;
  } });
  S.push({ act: 3, title: 'Checkable answers: GRPO and reasoning models', scale: 'verifiable rewards · group advantages', draw: function () {
    var ok = [1, 0, 0, 1, 1, 0, 0, 0], A0 = C.groupAdvantages(ok, 'grpo'), s = '';
    s += G(box(20, 150, 110, 60, 'one maths', 'problem', 'k1'), 0);
    ok.forEach(function (v, i) {
      var y = 30 + i * 38;
      s += G(P('M130 180 L170 ' + (y + 14), 'ln2') + R(172, y, 140, 28, v ? 'good' : 'bad', 5) + T(182, y + 18, 'answer ' + (i + 1) + (v ? '  ✓' : '  ✗'), 'sm'), 0.3 + i * 0.08);
      var w = A0[i] * 70; s += G(P('M480 ' + y + ' V' + (y + 28), 'ln2') + R(w >= 0 ? 480 : 480 + w, y + 6, Math.abs(w), 16, v ? 'k3' : 'k5', 3) + T(w >= 0 ? 486 + w : 474 + w, y + 18, (A0[i] >= 0 ? '+' : '−') + Math.abs(A0[i]).toFixed(2), 'sm' + (w < 0 ? ' end' : '')), 1.2 + i * 0.05);
    });
    s += G(T(396, 190, 'a program', 'sm mid') + T(396, 204, 'checks each', 'sm mid') + A(330, 180, 380, 180), 1.0);
    s += G(T(320, 356, 'Sample a group, grade with code, compare each answer with its own group. No critic.', 'ui mid'), 1.7);
    s += G(T(320, 380, 'Run long enough on hard problems and long chains of reasoning emerge (DeepSeek-R1).', 'ui mid acc'), 2.0);
    return s;
  } });
  S.push({ act: 3, title: 'Where RL meets computer vision', scale: 'four proven patterns', draw: function () {
    var s = '';
    function q(x, y, k, t1, t2, t3, d) { return G(R(x, y, 290, 130, k, 10) + T(x + 145, y + 32, t1, 'h mid') + T(x + 145, y + 54, t2, 'sm mid') + T(x + 145, y + 100, t3, 'sm mid'), d); }
    s += q(20, 20, 'k3', 'RL that sees', 'a CNN is the policy’s eyes', 'DQN · DrQ · IMPALA encoder', 0);
    s += q(330, 20, 'k6', 'RL that trains a vision model', 'optimise a metric you cannot differentiate', 'SCST · task rewards', 0.4);
    s += q(20, 170, 'k2', 'RL that designs and shrinks CNNs', 'choose layers, augmentations, bit-widths', 'NAS · AutoAugment · AMC · HAQ', 0.8);
    s += q(330, 170, 'k1', 'RL that aligns generative vision', 'image models and VLMs as policies', 'DDPO · Diffusion-DPO · Visual-RFT', 1.2);
    s += G(T(320, 340, 'The left column is robotics’ half of the story; the right column is training’s half.', 'ui mid'), 1.6);
    s += G(T(320, 364, 'The bottom-left one is model optimisation — your day job — done by an RL agent.', 'ui mid acc'), 1.9);
    return s;
  } });

  // ---------------- Act V: your two jobs
  S.push({ act: 4, title: 'Job 1 · put RL to work on a vision problem', scale: 'chapters 19–20', draw: function () {
    var s = '';
    s += G(T(170, 30, 'a policy that sees', 'h mid t3') + box(40, 50, 260, 46, 'pixels → frame stack → random shift', '', 'k1') + A(170, 96, 170, 112) + box(40, 114, 260, 46, 'IMPALA-style ResNet encoder', '', 'k6') + A(170, 160, 170, 176) + box(40, 178, 260, 46, 'PPO (parallel sims) or SAC/DrQ-v2', '', 'k3'), 0);
    s += G(T(480, 30, 'RL that optimises a CNN', 'h mid t2') + box(340, 50, 280, 46, 'decision per layer: bits, pruning ratio', '', 'k2') + A(480, 96, 480, 112) + box(340, 114, 280, 46, 'reward: accuracy, under a size/latency budget', '', 'k6') + A(480, 160, 480, 176) + box(340, 178, 280, 46, 'REINFORCE with a group baseline', '', 'k3'), 0.8);
    s += G(T(320, 282, 'Or treat your detector or captioner as a policy and its metric as the reward:', 'ui mid'), 1.6);
    s += G(T(320, 306, 'fine-tune on mAP or CIDEr directly, with the model’s own greedy output as baseline.', 'ui mid'), 1.8);
    s += G(T(320, 346, 'Every piece of these recipes is introduced on the pathway before you need it.', 'ui mid acc'), 2.2);
    return s;
  } });
  S.push({ act: 4, title: 'Job 2 · post-train a small language model with RL', scale: 'chapter 18 · one GPU', draw: function () {
    var s = '', st = [['Qwen2.5-0.5B-Instruct', 'any small instruct model', 'k1'], ['SFT (optional)', 'LoRA, teach the format', 'k2'], ['GRPO', 'reward: correct + format', 'k3'], ['evaluate', 'held-out accuracy, seeds', 'acb']];
    st.forEach(function (q, i) { var x = 14 + i * 156; s += G(box(x, 60, 144, 74, q[0], q[1], q[2]), i * 0.3); if (i < 3) s += G(A(x + 145, 97, x + 154, 97), i * 0.3); });
    s += G(R(60, 170, 520, 112, 'bk', 10) + T(80, 196, 'from trl import GRPOConfig, GRPOTrainer', 'code') + T(80, 218, 'def correct(completions, answer, **kw): ...', 'code') + T(80, 240, 'trainer = GRPOTrainer(model, reward_funcs=[correct, fmt], ...)', 'code') + T(80, 262, 'trainer.train()', 'code'), 1.3);
    s += G(T(320, 320, 'The whole loop is: sample a group of answers, grade them, push up the good ones,', 'ui mid'), 1.9);
    s += G(T(320, 344, 'stay close to the reference. You will understand every word of that line by Step 19.', 'ui mid acc'), 2.2);
    return s;
  } });
  S.push({ act: 4, title: 'Two worlds, one core — and the road from here', scale: 'the whole map', draw: function () {
    var s = '';
    s += G(R(20, 30, 180, 270, 'k3', 12) + T(110, 56, 'robots & agents', 'h mid t3') + ['continuous control', 'sim-to-real', 'SAC · TD3', 'world models', 'imitation, offline'].map(function (x, i) { return T(110, 92 + i * 34, x, 'sm mid'); }).join(''), 0.6);
    s += G(R(440, 30, 180, 270, 'k6', 12) + T(530, 56, 'training models', 'h mid t6') + ['the LLM as a policy', 'RLHF · DPO', 'GRPO · RLVR', 'reward hacking, KL', 'RL for vision models'].map(function (x, i) { return T(530, 92 + i * 34, x, 'sm mid'); }).join(''), 0.9);
    s += G(R(215, 50, 210, 230, 'k1', 12) + T(320, 76, 'shared core', 'h mid t1') + ['MDP, return, policy', 'values & Bellman', 'exploration', 'TD and Q-learning', 'policy gradient', 'actor-critic, PPO'].map(function (x, i) { return T(320, 108 + i * 28, x, 'sm mid'); }).join(''), 0);
    s += G(T(320, 340, 'Every term in this guide wears one of these three colours.', 'ui mid'), 1.4);
    s += G(T(320, 364, 'Twenty-one steps teach the centre first, then each world, then how to work.', 'ui mid acc'), 1.7);
    return s;
  } });

  // ------------------------------------------------------------ the stage machinery
  var stage = root.querySelector('.sc-stage'), view = root.querySelector('.sc-view');
  var titleEl = root.querySelector('.sc-title'), actEl = root.querySelector('.sc-act'), scaleEl = root.querySelector('.sc-scale'), numEl = root.querySelector('.sc-num');
  var strip = root.querySelector('.sc-strip'), legend = root.querySelector('.sc-legend');
  var steps = Array.prototype.slice.call(root.querySelectorAll('.sc-step'));
  var cur = -1, stop = null, layer = null;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (strip) {
    S.forEach(function (sc, i) {
      if (i && S[i - 1].act !== sc.act) { var gp = document.createElement('span'); gp.className = 'gap'; strip.appendChild(gp); }
      var b = document.createElement('button'); b.type = 'button'; b.title = (i + 1) + ' · ' + sc.title; b.setAttribute('aria-label', 'Scene ' + (i + 1) + ': ' + sc.title);
      b.addEventListener('click', function () { var t = steps.filter(function (x) { return +x.getAttribute('data-scene') === i; })[0]; if (t) t.scrollIntoView({ behavior: 'smooth', block: 'center' }); });
      strip.appendChild(b);
    });
  }
  if (legend) legend.innerHTML = ACTS.map(function (a, i) { return '<span data-a="' + i + '">' + a + '</span>'; }).join('');
  // on a phone the 640-wide frame is drawn at about half size: crop it to what the scene actually draws
  function fit(svg) {
    try {
      var b = svg.getBBox(), m = 10, x0 = Math.max(0, b.x - m), y0 = Math.max(0, b.y - m),
        x1 = Math.min(640, b.x + b.width + m), y1 = Math.min(420, b.y + b.height + m);
      if (x1 - x0 > 100 && y1 - y0 > 60) svg.setAttribute('viewBox', [x0, y0, x1 - x0, y1 - y0].map(Math.round).join(' '));
    } catch (e) {}
  }
  function show(i) {
    if (i === cur || !S[i]) return;
    var sc = S[i], back = i < cur;
    if (stop) { stop(); stop = null; }
    var old = layer;
    layer = document.createElement('div');
    layer.className = 'sc-layer ' + (back ? 'zout' : 'zside');
    layer.innerHTML = '<svg class="fg sc-fg" viewBox="0 0 640 420" role="img" aria-label="' + esc(sc.title) + '">' + sc.draw() + '</svg>';
    view.appendChild(layer);
    if (window.innerWidth <= 900 && !sc.run) fit(layer.querySelector('svg'));   // live scenes grow as they run: keep their full frame
    if (sc.run && !reduce) stop = sc.run(layer.querySelector('svg'));
    void layer.offsetWidth;
    layer.classList.remove('zin', 'zout', 'zside');
    if (old) {
      old.classList.add(back ? 'gone-in' : 'gone-side');
      setTimeout(function () { if (old.parentNode) old.parentNode.removeChild(old); }, 800);
    }
    cur = i;
    if (titleEl) titleEl.textContent = sc.title;
    if (actEl) actEl.textContent = 'Act ' + ['I', 'II', 'III', 'IV', 'V'][sc.act] + ' · ' + ACTS[sc.act];
    if (scaleEl) scaleEl.textContent = sc.scale;
    if (numEl) numEl.textContent = 'scene ' + (i + 1) + ' / ' + S.length;
    if (strip) Array.prototype.forEach.call(strip.querySelectorAll('button'), function (b, k) { b.classList.toggle('on', k === i); b.classList.toggle('past', k < i); });
    if (legend) Array.prototype.forEach.call(legend.children, function (sp) { sp.classList.toggle('on', +sp.getAttribute('data-a') === sc.act); });
    steps.forEach(function (st) { st.classList.toggle('on', +st.getAttribute('data-scene') === i); });
  }
  // the reading line: middle of the window on wide screens, below the sticky stage on phones
  var ticking = false;
  function pick() {
    ticking = false;
    var narrow = window.innerWidth <= 900, line = window.innerHeight * (narrow ? .72 : .5), best = null, bd = Infinity;
    steps.forEach(function (st) {
      var r = st.querySelector('.sc-card') ? st.querySelector('.sc-card').getBoundingClientRect() : st.getBoundingClientRect();
      var d = r.top <= line && r.bottom >= line ? 0 : Math.min(Math.abs(r.top - line), Math.abs(r.bottom - line));
      if (d < bd) { bd = d; best = st; }
    });
    if (best) show(+best.getAttribute('data-scene'));
  }
  window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(pick); } }, { passive: true });
  window.addEventListener('resize', pick);
  stage.classList.add('ready');
  var ns = root.querySelector('.sc-noscript'); if (ns) ns.parentNode.removeChild(ns);
  pick(); if (cur < 0) show(0);
  window.RLScrolly = { scenes: S.length, show: show };
})();
