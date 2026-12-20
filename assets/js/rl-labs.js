/* ==========================================================================
   Reinforcement Learning — the Bench: interactive labs.
   <div class="lab" data-lab="NAME" id="lab-NAME"></div> is built by LABS[NAME].
   All arithmetic and every simulation lives in rl-core.js (window.RLC) so
   tools/test_labs.js can check it against the numbers printed in the pages.
   Random experiments use seeded generators: same settings, same result.
   ========================================================================== */
(function () {
  'use strict';
  var C = window.RLC;
  if (!C) return;
  var LABS = {};
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function fmt(v, d) { if (!isFinite(v)) return '∞'; return (v < 0 ? '−' : '') + Math.abs(v).toFixed(d == null ? 3 : d); }

  function frame(el, title, desc) {
    el.innerHTML = '<div class="lab-h"><span class="lk">lab</span><b>' + esc(title) + '</b><span class="lh-led" aria-hidden="true"></span></div><div class="lab-b">' + (desc ? '<p class="lab-d">' + desc + '</p>' : '') + '<div class="lab-grid"><div class="ctl"></div><div class="lab-out"><div class="lab-vis"></div><div class="readout"></div><div class="lab-msg"></div></div></div></div>';
    var o = { ctl: el.querySelector('.ctl'), vis: el.querySelector('.lab-vis'), ro: el.querySelector('.readout'), msg: el.querySelector('.lab-msg'), v: {} };
    o.range = function (key, label, min, max, step, val, show) {
      var w = document.createElement('label');
      w.innerHTML = '<span class="row"><span>' + label + '</span><output></output></span><input type="range" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '">';
      var inp = w.querySelector('input'), out = w.querySelector('output');
      var upd = function () { o.v[key] = +inp.value; out.textContent = show ? show(+inp.value) : inp.value; };
      inp.addEventListener('input', function () { upd(); o.run(); }); upd(); o.ctl.appendChild(w); return inp;
    };
    o.select = function (key, label, opts, val) {
      var w = document.createElement('label'), h = '<span>' + label + '</span><select>';
      opts.forEach(function (op) { h += '<option value="' + op[0] + '"' + (op[0] === val ? ' selected' : '') + '>' + esc(op[1]) + '</option>'; });
      w.innerHTML = h + '</select>';
      var s = w.querySelector('select'); o.v[key] = s.value;
      s.addEventListener('change', function () { o.v[key] = s.value; o.run(); }); o.ctl.appendChild(w); return s;
    };
    o.check = function (key, label, val) {
      var w = document.createElement('label'); w.className = 'row';
      w.innerHTML = '<span>' + label + '</span><input type="checkbox"' + (val ? ' checked' : '') + '>';
      var c = w.querySelector('input'); o.v[key] = c.checked;
      c.addEventListener('change', function () { o.v[key] = c.checked; o.run(); }); o.ctl.appendChild(w); return c;
    };
    o.buttons = function (list) {
      var d = document.createElement('div'); d.className = 'chips-row';
      d.innerHTML = list.map(function (b) { return '<button type="button" class="lb" data-b="' + b[0] + '">' + esc(b[1]) + '</button>'; }).join('');
      o.ctl.appendChild(d); return d;
    };
    o.readout = function (items) { o.ro.innerHTML = items.map(function (it) { return '<div class="' + (it[2] || '') + '"><b>' + it[1] + '</b><span>' + it[0] + '</span></div>'; }).join(''); };
    o.say = function (html) { o.msg.innerHTML = html; o.msg.hidden = !html; };
    o.run = function () {};
    return o;
  }
  function svgW(w, h, inner) { return '<svg class="fg" viewBox="0 0 ' + w + ' ' + h + '" role="img">' + inner + '</svg>'; }
  function tx(x, y, s, c) { return '<text x="' + x + '" y="' + y + '"' + (c ? ' class="' + c + '"' : '') + '>' + esc(s) + '</text>'; }
  function rc(x, y, w, h, c, rx) { return '<rect x="' + x + '" y="' + y + '" width="' + Math.max(0, w) + '" height="' + Math.max(0, h) + '" rx="' + (rx == null ? 3 : rx) + '" class="' + c + '"/>'; }
  function poly(pts) { return pts.map(function (q, i) { return (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1); }).join(' '); }
  // Line chart: series = [{ys, cls, label}], x from 0..n-1
  function chart(series, o) {
    o = o || {};
    var W = o.W || 460, H = o.H || 220, L = 44, R = 10, T = 12, B = 30, n = 0, lo = o.lo, hi = o.hi;
    series.forEach(function (s) { n = Math.max(n, s.ys.length); if (lo == null || hi == null) s.ys.forEach(function (v) { if (o.lo == null) lo = lo == null ? v : Math.min(lo, v); if (o.hi == null) hi = hi == null ? v : Math.max(hi, v); }); });
    if (hi === lo) hi = lo + 1;
    var x = function (i) { return L + i / Math.max(1, n - 1) * (W - L - R); }, y = function (v) { return T + (hi - v) / (hi - lo) * (H - T - B); };
    var s = '<path class="axis" d="M' + L + ' ' + T + ' V' + (H - B) + ' H' + (W - R) + '"/>';
    (o.ticks || [lo, (lo + hi) / 2, hi]).forEach(function (v) { s += tx(L - 5, y(v) + 4, o.fmtY ? o.fmtY(v) : (+v.toFixed(2)).toString(), 'sm end') + '<path class="ln2" d="M' + L + ' ' + y(v) + ' H' + (W - R) + '"/>'; });
    if (o.hline != null) s += '<path class="ac dash" d="M' + L + ' ' + y(o.hline) + ' H' + (W - R) + '"/>';
    series.forEach(function (sr) { s += '<path class="' + sr.cls + '" d="' + poly(sr.ys.map(function (v, i) { return [x(i), y(Math.max(lo, Math.min(hi, v)))]; })) + '"/>'; });
    var nl = series.filter(function (sr) { return sr.label; }).length, ly = o.legend === 'tr' ? T + 4 : H - B - 8 - nl * 15;
    series.forEach(function (sr) { if (sr.label) { s += '<path class="' + sr.cls + '" d="M' + (W - R - 130) + ' ' + (ly + 4) + ' h16"/>' + tx(W - R - 110, ly + 8, sr.label, 'sm'); ly += 15; } });
    if (o.xlab) s += tx((L + W - R) / 2, H - 6, o.xlab, 'sm mid');
    return svgW(W, H, s);
  }

  // ---------------------------------------------------------------- Step 3: discounted return
  LABS.discount = function (el) {
    var o = frame(el, 'Discounted return, reward by reward', 'An episode pays 1 point now and then, and a big 10 at the end. Slide γ: the bars show how much each reward counts towards the return G₀ seen from the start.');
    var R = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 10];
    o.range('g', 'discount γ', 0, 1, 0.01, 0.9, function (v) { return v.toFixed(2); });
    o.check('late', 'make the big reward 10 steps later', false);
    o.run = function () {
      var g = o.v.g, rs = o.v.late ? R.slice(0, -1).concat(new Array(10).fill(0), [10]) : R, Gs = C.returnsToGo(rs, g), W = 480, H = 190, n = rs.length, bw = (W - 20) / n, s = '';
      rs.forEach(function (rr, k) { var w = Math.pow(g, k) * rr, hh = w / 10 * 120, hf = rr / 10 * 120; s += rc(10 + k * bw, 140 - hf, bw - 2, hf, 'bk', 1) + rc(10 + k * bw, 140 - hh, bw - 2, hh, rr >= 10 ? 'acb' : 'k1', 1); });
      s += tx(10, 160, 'step 0', 'sm') + tx(W - 10, 160, 'step ' + (n - 1), 'sm end') + tx(10, 180, 'grey: the reward · coloured: what it is worth from step 0 (rₖ · γᵏ)', 'sm');
      o.vis.innerHTML = svgW(W, H, s);
      var hz = C.horizon(g);
      o.readout([['G₀ (return from the start)', fmt(Gs[0], 2), 'hl'], ['undiscounted sum', String(rs.reduce(function (a, b) { return a + b; }, 0))], ['effective horizon 1/(1−γ)', g < 1 ? fmt(hz, 1) + ' steps' : '∞'], ['the final 10 is worth', fmt(10 * Math.pow(g, n - 1), 3)]]);
      o.say(g === 0 ? '<b>γ = 0: a completely short-sighted agent.</b> Only the immediate reward counts.' : g >= 0.99 ? '<b>γ near 1: a patient agent.</b> The final 10 dominates the return even though it is far away.' : 'With γ = ' + g.toFixed(2) + ', rewards more than about ' + Math.round(hz) + ' steps away barely count. ' + (o.v.late ? 'Delaying the big reward by 10 steps cut its worth by a factor of γ¹⁰ = ' + Math.pow(g, 10).toFixed(3) + '.' : 'Tick the box to delay the big reward and see what waiting costs.'));
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 5: value iteration
  LABS.valueiter = function (el) {
    var o = frame(el, 'Value iteration, sweep by sweep', 'Each sweep applies the Bellman optimality update to every square at once: V(s) ← max over actions of the expected r + γV(s′). Watch value spread out from the ★, one square per sweep.');
    o.range('k', 'sweeps done', 0, 14, 1, 0);
    o.range('g', 'discount γ', 0.5, 0.99, 0.01, 0.9, function (v) { return v.toFixed(2); });
    o.range('slip', 'slip probability', 0, 0.4, 0.05, 0, function (v) { return (v * 100).toFixed(0) + '%'; });
    o.check('pi', 'show greedy policy', true);
    o.run = function () {
      var g = C.grid(Object.assign({}, C.HOME_GRID, { slip: o.v.slip })), vi = C.valueIteration(g, o.v.g, o.v.k), full = C.valueIteration(g, o.v.g), cs = 50, s = '';
      for (var i = 0; i < g.n; i++) {
        var x = (i % g.w) * cs, y = Math.floor(i / g.w) * cs, k = g.kind[i], v = vi.V[i];
        s += '<rect x="' + (x + 1) + '" y="' + (y + 1) + '" width="' + (cs - 2) + '" height="' + (cs - 2) + '" rx="4" class="cell ' + k + (i === g.start ? ' start' : '') + '"/>';
        if (k === '' && v) s += '<rect class="vheat" x="' + (x + 4) + '" y="' + (y + 4) + '" width="' + (cs - 8) + '" height="' + (cs - 8) + '" rx="3" style="fill:var(' + (v > 0 ? '--c3' : '--c5') + ');fill-opacity:' + Math.min(0.5, Math.abs(v) * 0.45 + 0.05).toFixed(2) + '"/>';
        if (k === '') s += tx(x + cs - 4, y + cs - 5, v.toFixed(2), 'sm end');
        if (k === 'goal') s += tx(x + cs / 2, y + cs / 2 + 6, '★', 'lg mid');
        if (k === 'pit') s += tx(x + cs / 2, y + cs / 2 + 4, '−1', 'h mid');
        if (o.v.pi && k === '' && v !== 0) { var a = vi.pi[i], d = C.ACTIONS[a], cx = x + cs / 2, cy = y + cs / 2 - 4; s += '<path class="parrow" d="M' + (cx - d[0] * 9) + ' ' + (cy - d[1] * 9) + ' L' + (cx + d[0] * 9) + ' ' + (cy + d[1] * 9) + '"/>' + '<circle cx="' + (cx + d[0] * 9) + '" cy="' + (cy + d[1] * 9) + '" r="2.5" class="acf"/>'; }
      }
      o.vis.innerHTML = svgW(g.w * cs, g.h * cs, s);
      var dl = vi.deltas.length ? vi.deltas[vi.deltas.length - 1] : 0;
      o.readout([['V(start) now', fmt(vi.V[g.start], 3), 'hl'], ['V*(start), converged', fmt(full.V[g.start], 3)], ['largest change, last sweep', o.v.k ? fmt(dl, 4) : '—'], ['sweeps to converge', String(full.sweeps)]]);
      o.say(o.v.k === 0 ? 'All values start at 0. Press the slider forward one sweep at a time.' : vi.V[g.start] === 0 ? 'After ' + o.v.k + ' sweep' + (o.v.k > 1 ? 's' : '') + ' the news of the ★ has travelled ' + o.v.k + ' squares. The start is 10 moves away, so it still reads 0.' : (Math.abs(vi.V[g.start] - full.V[g.start]) < 1e-6 ? 'Converged: every value now satisfies the Bellman optimality equation. ' : 'The start has heard about the ★. ') + (o.v.slip ? 'With a slippery floor the arrows near the pit point away from it: a slip into −1 is a real risk.' : 'With no slip, V*(start) = γ⁹ — the reward is 10 moves away and the last move pays it.'));
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 6: bandits
  LABS.bandit = function (el) {
    var o = frame(el, 'Ten-armed bandit: ε-greedy, UCB, Thompson', '200 independent runs of 1,000 pulls each on random ten-armed bandits (true means drawn from N(0, 1), rewards with unit noise). Lines are averages over the runs.');
    o.range('eps', 'ε for ε-greedy', 0, 0.3, 0.01, 0.1, function (v) { return v.toFixed(2); });
    o.range('c', 'c for UCB', 0.25, 4, 0.25, 2, function (v) { return v.toFixed(2); });
    o.select('show', 'plot', [['opt', '% of pulls on the best arm'], ['r', 'average reward']], 'opt');
    var cache = {};
    function run(m, p) { var k = m + p; if (!cache[k]) cache[k] = C.banditRun(m, p, { runs: 200 }, 7); return cache[k]; }
    o.run = function () {
      var G = run('greedy', 0), E = run('egreedy', o.v.eps), U = run('ucb', o.v.c), T = run('thompson', 0), key = o.v.show === 'opt' ? 'opt' : 'avgR';
      var sm = function (r) { return C.smooth(r[key], 0.9).filter(function (_, i) { return i % 5 === 0; }); };
      o.vis.innerHTML = chart([{ ys: sm(G), cls: 'curve4', label: 'greedy' }, { ys: sm(E), cls: 'curve2', label: 'ε-greedy' }, { ys: sm(U), cls: 'curve', label: 'UCB' }, { ys: sm(T), cls: 'curve3', label: 'Thompson' }],
        { lo: 0, hi: key === 'opt' ? 1 : 1.6, ticks: key === 'opt' ? [0, 0.5, 1] : [0, 0.8, 1.6], fmtY: key === 'opt' ? function (v) { return Math.round(v * 100) + '%'; } : null, xlab: 'pulls (0 → 1,000)' });
      var last = function (r) { return C.mean(r[key].slice(-100)); }, f = key === 'opt' ? function (v) { return Math.round(v * 100) + '%'; } : function (v) { return v.toFixed(2); };
      o.readout([['greedy', f(last(G))], ['ε-greedy', f(last(E))], ['UCB', f(last(U)), 'hl'], ['Thompson', f(last(T))]]);
      o.say('Last 100 pulls. <b>Greedy</b> locks on to whichever arm looked good first and stays there. <b>ε-greedy</b> keeps exploring at random forever, so it never exceeds about ' + Math.round((1 - o.v.eps + o.v.eps / 10) * 100) + '% on the best arm. <b>UCB</b> explores arms in proportion to how uncertain they are; <b>Thompson sampling</b> picks each arm with the probability that it is the best.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 7: random walk TD vs MC
  LABS.tdwalk = function (el) {
    var o = frame(el, 'Random walk: Monte Carlo versus TD', 'Five states A–E in a row; start in C, step left or right at random; reaching the right end pays 1, the left end 0. True values are 1/6 … 5/6. RMS error of the value estimates, averaged over 100 runs.');
    o.range('a', 'step size α', 0.01, 0.3, 0.01, 0.1, function (v) { return v.toFixed(2); });
    o.range('ep', 'episodes', 10, 200, 10, 100);
    var cache = {};
    function run(m, a, n) { var k = m + a + ':' + n; if (!cache[k]) cache[k] = C.randomWalk(m, a, n, 100, 11); return cache[k]; }
    o.run = function () {
      var td = run('td', o.v.a, o.v.ep), mc = run('mc', o.v.a, o.v.ep);
      o.vis.innerHTML = chart([{ ys: td, cls: 'curve', label: 'TD(0)' }, { ys: mc, cls: 'curve2', label: 'Monte Carlo' }], { lo: 0, hi: 0.3, ticks: [0, 0.1, 0.2, 0.3], legend: 'tr', xlab: 'episodes (0 → ' + o.v.ep + ')' });
      o.readout([['TD(0) error at the end', fmt(td[o.v.ep]), 'hl'], ['MC error at the end', fmt(mc[o.v.ep])], ['TD better?', td[o.v.ep] < mc[o.v.ep] ? 'yes' : 'no']]);
      o.say('Both start at 0.5 everywhere. ' + (td[o.v.ep] < mc[o.v.ep] ? 'TD learns faster here: every step updates a value from its neighbour’s estimate, so information flows within an episode. ' : '') + 'Large α learns fast but plateaus higher — the estimates keep jumping around. Small α is slower but settles closer to the truth. This is Example 6.2 of Sutton &amp; Barto.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 8: watch Q-learning learn
  LABS.gridlearn = function (el) {
    var o = frame(el, 'Watch Q-learning learn', 'A Q-learning agent on the gridworld. Run episodes and watch the value of each square (the best Q in it) spread back from the ★. The lower chart is the return of each episode.');
    var ag = null, seed = 1, cfg = '';
    o.range('alpha', 'learning rate α', 0.05, 1, 0.05, 0.5, function (v) { return v.toFixed(2); });
    o.range('eps', 'exploration ε', 0, 0.5, 0.05, 0.1, function (v) { return v.toFixed(2); });
    o.select('m', 'update rule', [['q', 'Q-learning (max over next actions)'], ['sarsa', 'SARSA (the next action actually taken)']], 'q');
    var bs = o.buttons([['1', '+1 episode'], ['10', '+10'], ['100', '+100'], ['r', 'reset']]);
    function make() { ag = C.QAgent(C.grid(C.HOME_GRID), { alpha: o.v.alpha, eps: o.v.eps, gamma: 0.9, method: o.v.m }, seed); cfg = o.v.alpha + ':' + o.v.eps + ':' + o.v.m; }
    bs.addEventListener('click', function (e) { var b = e.target.getAttribute('data-b'); if (!b) return; if (b === 'r') { seed++; make(); } else ag.runEpisodes(+b); o.run(true); });
    o.run = function (keep) {
      if (!ag || (!keep && cfg !== o.v.alpha + ':' + o.v.eps + ':' + o.v.m)) make();
      ag.opts.alpha = o.v.alpha; ag.opts.eps = o.v.eps;
      var g = C.grid(C.HOME_GRID), V = ag.V(), cs = 46, s = '';
      for (var i = 0; i < g.n; i++) {
        var x = (i % g.w) * cs, y = Math.floor(i / g.w) * cs, k = g.kind[i], v = V[i];
        s += '<rect x="' + (x + 1) + '" y="' + (y + 1) + '" width="' + (cs - 2) + '" height="' + (cs - 2) + '" rx="4" class="cell ' + k + (i === g.start ? ' start' : '') + '"/>';
        if (k === '' && v) s += '<rect class="vheat" x="' + (x + 4) + '" y="' + (y + 4) + '" width="' + (cs - 8) + '" height="' + (cs - 8) + '" rx="3" style="fill:var(' + (v > 0 ? '--c3' : '--c5') + ');fill-opacity:' + Math.min(0.5, Math.abs(v) * 0.45 + 0.05).toFixed(2) + '"/>';
        if (k === '') s += tx(x + cs - 4, y + cs - 5, v.toFixed(2), 'sm end');
        if (k === 'goal') s += tx(x + cs / 2, y + cs / 2 + 6, '★', 'lg mid');
        if (k === 'pit') s += tx(x + cs / 2, y + cs / 2 + 4, '−1', 'h mid');
      }
      var path = C.greedyPath(g, ag.greedy);
      if (ag.episodes()) s += '<path class="trail" d="' + poly(path.map(function (st) { return [(st % g.w) * cs + cs / 2, Math.floor(st / g.w) * cs + cs / 2]; })) + '"/>';
      var R = ag.returns.length ? C.smooth(ag.returns, 0.9) : [0];
      o.vis.innerHTML = svgW(g.w * cs, g.h * cs, s) + chart([{ ys: R, cls: 'curve' }], { W: 460, H: 120, lo: -1, hi: 1, ticks: [-1, 0, 1], hline: Math.pow(0.9, 9), xlab: 'episodes' });
      var reached = C.gridTerminal(g, path[path.length - 1]) && g.kind[path[path.length - 1]] === 'goal';
      o.readout([['episodes', String(ag.episodes())], ['V(start)', fmt(V[g.start]), 'hl'], ['optimal V*(start)', fmt(Math.pow(0.9, 9))], ['greedy path', reached ? (path.length - 1) + ' moves' : 'not yet']]);
      o.say(!ag.episodes() ? 'Nothing learned yet. Press <b>+1 episode</b>: the first episode is a long random wander until the agent bumps into the ★ (or the pit).' : reached && path.length - 1 === 10 ? 'The greedy path (line) is now the shortest, 10 moves. ' + (o.v.m === 'sarsa' ? 'SARSA values sit a little below Q-learning’s: they include the cost of its own ε-random moves.' : 'The dashed line in the chart is γ⁹ ≈ 0.387, the best possible return; episodes fall short of it only because of ε-random moves.') : 'Values have started to spread back from the ★. Keep going.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Ch 6: cliff walking
  LABS.cliff = function (el) {
    var o = frame(el, 'Cliff walking: SARSA versus Q-learning', 'A 4 × 12 grid: −1 per step, −100 and back to start for stepping off the cliff along the bottom edge. Both agents explore with ε-greedy. The chart shows the reward per episode while learning (smoothed, averaged over 50 runs).');
    o.range('eps', 'exploration ε', 0, 0.3, 0.05, 0.1, function (v) { return v.toFixed(2); });
    var cache = {};
    function run(m, e) { var k = m + e; if (!cache[k]) cache[k] = C.cliffRun(m, { eps: e, runs: 50 }, 3); return cache[k]; }
    o.run = function () {
      var s = run('sarsa', o.v.eps), q = run('q', o.v.eps);
      o.vis.innerHTML = chart([{ ys: C.smooth(s.sums, 0.9), cls: 'curve3', label: 'SARSA' }, { ys: C.smooth(q.sums, 0.9), cls: 'curve', label: 'Q-learning' }], { lo: -100, hi: 0, ticks: [-100, -50, -13, 0], xlab: 'episodes (0 → 500)', hline: -13 });
      var ls = C.mean(s.sums.slice(-100)), lq = C.mean(q.sums.slice(-100));
      o.readout([['SARSA, last 100', fmt(ls, 1)], ['Q-learning, last 100', fmt(lq, 1)], ['SARSA path', (s.path.length - 1) + ' moves'], ['Q-learning path', (q.path.length - 1) + ' moves', 'hl']]);
      o.say(o.v.eps === 0 ? 'With ε = 0 neither agent explores after its values settle, and both end up on the 13-move edge path (−13, the dashed line). The difference is entirely about learning <i>while exploring</i>.' : 'Q-learning learns the optimal 13-move path along the edge, but it keeps exploring with ε = ' + o.v.eps.toFixed(2) + ' and occasionally falls: ' + fmt(lq, 1) + ' per episode. SARSA learns that its own random steps are dangerous near the edge and takes a safer, longer path: ' + fmt(ls, 1) + '. This is the on-policy / off-policy difference in one picture.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 11: REINFORCE
  LABS.reinforce = function (el) {
    var o = frame(el, 'REINFORCE, with and without a baseline', 'A softmax policy over three actions with average rewards 4.6, 5.0 and 5.4 (plus noise). Every reward is positive, so without a baseline every sampled action gets pushed <i>up</i> — only by different amounts. Lines: probability of the best action, averaged over 200 runs.');
    o.range('lr', 'learning rate', 0.01, 0.2, 0.01, 0.05, function (v) { return v.toFixed(2); });
    o.range('noise', 'reward noise (std)', 0, 3, 0.5, 1, function (v) { return v.toFixed(1); });
    var cache = {};
    function run(b, lr, nz) { var k = b + ':' + lr + ':' + nz; if (!cache[k]) cache[k] = C.reinforceRun(b, { lr: lr, noise: nz }, 5); return cache[k]; }
    o.run = function () {
      var nb = run(false, o.v.lr, o.v.noise), wb = run(true, o.v.lr, o.v.noise), v0 = C.reinforceGradVar(0, o.v.noise), v5 = C.reinforceGradVar(5, o.v.noise);
      o.vis.innerHTML = chart([{ ys: wb, cls: 'curve3', label: 'with baseline' }, { ys: nb, cls: 'curve4', label: 'no baseline' }], { lo: 0, hi: 1, ticks: [0, 1 / 3, 1], fmtY: function (v) { return Math.round(v * 100) + '%'; }, xlab: 'updates (0 → 300)' });
      o.readout([['P(best) after 300, baseline', Math.round(wb[299] * 100) + '%', 'hl'], ['P(best) after 300, none', Math.round(nb[299] * 100) + '%'], ['gradient variance, no baseline', v0.variance.toFixed(2)], ['… with baseline b = 5', v5.variance.toFixed(2)]]);
      o.say('Both estimators have the same <b>expected</b> gradient (' + v0.mean.toFixed(3) + ' for the best action at the start). Subtracting a baseline only removes noise: here the variance drops ' + (v0.variance / v5.variance).toFixed(0) + '×. Raise the learning rate without a baseline and some runs lock on to the wrong action — the noise wins.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 12: GAE calculator
  LABS.gae = function (el) {
    var o = frame(el, 'GAE calculator', 'A five-step episode that ends with a reward of 1, and a critic whose value estimates are a little off. Slide λ to move between one-step TD advantages (λ = 0) and Monte Carlo advantages (λ = 1).');
    var R = [0, 0, 0, 0, 1], V = [0.30, 0.45, 0.30, 0.70, 0.85, 0];
    o.range('lam', 'λ', 0, 1, 0.05, 0.95, function (v) { return v.toFixed(2); });
    o.range('g', 'γ', 0.8, 1, 0.01, 0.99, function (v) { return v.toFixed(2); });
    o.run = function () {
      var res = C.gae(R, V, o.v.g, o.v.lam, [0, 0, 0, 0, 1]), W = 480, H = 194, s = '', y0 = 110, sc = 80;
      s += '<path class="ln2" d="M30 ' + y0 + ' H470"/>';
      R.forEach(function (rr, t) {
        var x = 40 + t * 88;
        s += tx(x + 34, 186, 't = ' + t + (rr ? ' · r = 1' : ''), 'sm mid');
        s += rc(x, y0 - V[t] * sc, 20, V[t] * sc, 'k1', 2) + rc(x + 24, Math.min(y0, y0 - res.deltas[t] * sc), 20, Math.abs(res.deltas[t]) * sc, 'k2', 2) + rc(x + 48, Math.min(y0, y0 - res.adv[t] * sc), 20, Math.abs(res.adv[t]) * sc, res.adv[t] >= 0 ? 'k3' : 'k5', 2);
        s += tx(x + 58, (res.adv[t] >= 0 ? y0 - res.adv[t] * sc - 4 : y0 - res.adv[t] * sc + 12), res.adv[t].toFixed(2), 'sm mid');
      });
      s += tx(30, 16, 'bars at each step, left to right: critic value V(sₜ) · TD error δₜ · advantage Âₜ', 'sm');
      o.vis.innerHTML = svgW(W, H, s);
      o.readout([['Â₀', fmt(res.adv[0]), 'hl'], ['δ₀ (one-step)', fmt(res.deltas[0])], ['value target V + Â at t = 0', fmt(res.returns[0])], ['Monte Carlo return − V₀', fmt(Math.pow(o.v.g, 4) - V[0])]]);
      o.say(o.v.lam === 0 ? '<b>λ = 0</b>: each advantage is just its own TD error. The critic’s mistakes leak straight in (bias), but there is very little noise.' : o.v.lam === 1 ? '<b>λ = 1</b>: Â₀ = γ⁴·1 − V(s₀), the Monte Carlo advantage. Unbiased, but in a longer, noisier episode every random reward along the way would add variance.' : 'Each advantage is a (γλ)-weighted sum of the TD errors from that step onward. Notice step 1: the critic was too optimistic there (V = 0.45, then 0.30), so its δ is negative — yet with λ near 1 the later good news still makes its advantage positive.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 13: PPO clip
  LABS.ppoclip = function (el) {
    var o = frame(el, 'PPO’s clipped objective', 'For one sampled action: the probability ratio r = π_new(a|s) / π_old(a|s), its advantage A, and PPO’s objective min(r·A, clip(r, 1−ε, 1+ε)·A). The gradient with respect to r is either A or zero.');
    o.range('r', 'ratio r', 0.3, 1.9, 0.01, 1.3, function (v) { return v.toFixed(2); });
    o.range('A', 'advantage A', -2, 2, 0.1, 1, function (v) { return v.toFixed(1); });
    o.range('eps', 'clip ε', 0.05, 0.4, 0.05, 0.2, function (v) { return v.toFixed(2); });
    o.run = function () {
      var r = o.v.r, A = o.v.A, e = o.v.eps, res = C.ppoClip(r, A, e), W = 480, H = 200, L = 40, Rr = 470, x = function (v) { return L + (v - 0.3) / 1.6 * (Rr - L); }, y = function (v) { return 100 - v * 40; }, s = '';
      s += rc(x(1 - e), 10, x(1 + e) - x(1 - e), 170, 'bk', 0) + '<path class="axis" d="M' + L + ' 10 V180 M' + L + ' ' + y(0) + ' H' + Rr + '"/>';
      var pts = [], un = [];
      for (var i = 0; i <= 160; i++) { var rv = 0.3 + i / 100; pts.push([x(rv), y(C.ppoClip(rv, A, e).obj)]); un.push([x(rv), y(rv * A)]); }
      s += '<path class="curve2 dash" style="opacity:.6" d="' + poly(un) + '"/><path class="curve" style="stroke-width:3" d="' + poly(pts) + '"/>';
      s += '<circle cx="' + x(r) + '" cy="' + y(res.obj) + '" r="6" class="agent"/>' + tx(x(1), 196, 'r = 1', 'sm mid');
      o.vis.innerHTML = svgW(W, H, s);
      o.readout([['r·A (unclipped)', fmt(res.unclipped, 2)], ['clipped term', fmt(res.clipped, 2)], ['objective = min', fmt(res.obj, 2), 'hl'], ['gradient d/dr', res.grad === 0 ? '0 (clipped)' : fmt(res.grad, 1)]]);
      o.say(A === 0 ? 'Zero advantage: the action was exactly as good as expected, so nothing should change.' : res.isClipped ? '<b>Clipped.</b> The new policy has already moved this action’s probability ' + (r > 1 ? 'up' : 'down') + ' by more than ε, in the direction the advantage asked for. The gradient is zero, so further epochs on this sample do nothing.' : (r > 1 + e || r < 1 - e) ? '<b>Outside the band but not clipped</b>: the policy moved the <i>wrong</i> way for this sample (' + (A > 0 ? 'a good action became less likely' : 'a bad action became more likely') + '). The min keeps the full, unclipped gradient so the mistake can be undone.' : 'Inside the band [' + (1 - e).toFixed(2) + ', ' + (1 + e).toFixed(2) + ']: an ordinary policy-gradient step, gradient = A.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 15: domain randomization
  LABS.domainrand = function (el) {
    var o = frame(el, 'Domain randomization: is reality inside?', 'A toy model. The policy is trained on simulators whose friction and motor strength are drawn from the box. It works best inside the box and degrades with distance outside it; a wider box costs a little peak performance. The real robot is the star — and in reality you would not know exactly where it is.');
    o.range('w', 'randomization width', 0.02, 0.9, 0.02, 0.1, function (v) { return v.toFixed(2); });
    o.range('rx', 'real friction', 0, 1, 0.01, 0.3, function (v) { return v.toFixed(2); });
    o.range('ry', 'real motor strength', 0, 1, 0.01, 0.62, function (v) { return v.toFixed(2); });
    o.run = function () {
      var hw = o.v.w / 2, box = { lo: [Math.max(0, 0.5 - hw), Math.max(0, 0.5 - hw)], hi: [Math.min(1, 0.5 + hw), Math.min(1, 0.5 + hw)] }, real = [o.v.rx, o.v.ry];
      var N = 24, cs = 200 / N, s = '';
      for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) { var v = C.drSuccess(box, [(i + 0.5) / N, 1 - (j + 0.5) / N]); if (v > 0.01) s += '<rect x="' + (20 + i * cs) + '" y="' + (10 + j * cs) + '" width="' + cs + '" height="' + cs + '" style="fill:var(--c3);fill-opacity:' + (v * 0.6).toFixed(2) + '"/>'; }
      s += '<rect x="20" y="10" width="200" height="200" class="ln2" style="fill:none"/>';
      s += '<rect x="' + (20 + box.lo[0] * 200) + '" y="' + (10 + (1 - box.hi[1]) * 200) + '" width="' + ((box.hi[0] - box.lo[0]) * 200) + '" height="' + ((box.hi[1] - box.lo[1]) * 200) + '" class="ac dash" style="fill:none"/>';
      s += tx(20 + real[0] * 200, 10 + (1 - real[1]) * 200 + 6, '★', 'lg mid acc');
      s += tx(120, 228, 'friction →', 'sm mid') + '<text class="sm" transform="translate(12 150) rotate(-90)">motor strength →</text>';
      var succ = C.drSuccess(box, real), peak = C.drSuccess(box, [0.5, 0.5]);
      s += tx(250, 40, 'success on the real robot', 'sm') + rc(250, 50, 200, 24, 'bk', 4) + rc(250, 50, 200 * succ, 24, succ > 0.7 ? 'k3' : succ > 0.3 ? 'k2' : 'k5', 4) + tx(256, 67, Math.round(succ * 100) + '%', 'h');
      s += tx(250, 110, 'success in the centre of the box', 'sm') + rc(250, 120, 200, 24, 'bk', 4) + rc(250, 120, 200 * peak, 24, 'k1', 4) + tx(256, 137, Math.round(peak * 100) + '%', 'h');
      o.vis.innerHTML = svgW(470, 236, s);
      var inside = real[0] >= box.lo[0] && real[0] <= box.hi[0] && real[1] >= box.lo[1] && real[1] <= box.hi[1];
      o.readout([['real-robot success', Math.round(succ * 100) + '%', 'hl'], ['best-case (in sim)', Math.round(peak * 100) + '%'], ['reality inside the box?', inside ? 'yes' : 'no']]);
      o.say(inside ? 'Reality is inside the training distribution: the policy transfers. The price of the wide box is a slightly more cautious policy (' + Math.round(peak * 100) + '% peak instead of 95%).' : 'Reality is outside the box: a policy that is excellent in its own simulator ' + (succ < 0.05 ? 'fails completely' : 'struggles') + ' on the real robot. This is the reality gap. Widen the box until the star is covered.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 17: KL-regularized optimum
  LABS.klreg = function (el) {
    var o = frame(el, 'The KL-regularized optimum', 'Four possible answers to a prompt. The reference model (the SFT model) gives them probabilities; a reward model scores them. The policy that maximises reward − β·KL(π ‖ π_ref) is π* ∝ π_ref · exp(r / β). Slide β.');
    var A = [['correct, polite', 0.25, 1.0], ['correct, terse', 0.15, 0.7], ['wrong, confident', 0.45, -0.5], ['flattering nonsense', 0.15, 0.9]];
    o.range('lb', 'β (KL strength), log scale', -3, 1, 0.05, -0.3, function (v) { return Math.pow(10, v).toFixed(3); });
    o.check('hack', 'reward model overrates “flattering nonsense”', false);
    o.run = function () {
      var beta = Math.pow(10, o.v.lb), pref = A.map(function (a) { return a[1]; }), r = A.map(function (a, i) { return i === 3 && o.v.hack ? 1.4 : a[2]; }), res = C.klTilt(pref, r, beta), s = '';
      A.forEach(function (a, i) {
        var y = 14 + i * 50;
        s += tx(10, y + 16, a[0], 'sm') + tx(10, y + 30, 'reward ' + r[i].toFixed(1), 'sm');
        s += rc(150, y, 300 * pref[i], 16, 'k1', 3) + rc(150, y + 20, 300 * res.pi[i], 16, i < 2 ? 'k3' : 'k5', 3) + tx(156 + 300 * Math.max(pref[i], 0), y + 12, (pref[i] * 100).toFixed(0) + '%', 'sm') + tx(156 + 300 * res.pi[i], y + 32, (res.pi[i] * 100).toFixed(1) + '%', 'sm');
      });
      s += tx(150, 216, 'blue: π_ref · coloured: π*', 'sm');
      o.vis.innerHTML = svgW(480, 222, s);
      o.readout([['β', beta.toFixed(3)], ['expected reward', res.reward.toFixed(3), 'hl'], ['KL(π* ‖ π_ref) nats', res.kl.toFixed(3)], ['objective', res.objective.toFixed(3)]]);
      o.say(beta > 3 ? '<b>Large β</b>: the KL term dominates and the policy stays almost exactly the reference model.' : beta < 0.03 ? '<b>Tiny β</b>: the policy puts nearly everything on the highest-reward answer' + (o.v.hack ? ' — which is now the flattering nonsense. The reward model was wrong, and optimising it hard exploited the mistake: reward hacking.' : '.') : 'A middle β moves probability towards high-reward answers while keeping the reference model’s spread.' + (o.v.hack ? ' Even here, the overrated answer is gaining. The KL term limits the damage; it cannot fix a wrong reward.' : ''));
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 18: Bradley–Terry and DPO
  LABS.bt = function (el) {
    var o = frame(el, 'Bradley–Terry and DPO’s implicit reward', 'Top: two answers with rewards r₁ and r₂; Bradley–Terry says P(1 preferred) = σ(r₁ − r₂). Bottom: in DPO the “reward” of an answer is β·log(π/π_ref); move the chosen and rejected log-ratios and watch the loss.');
    o.range('gap', 'reward gap r₁ − r₂', -4, 4, 0.1, 1, function (v) { return v.toFixed(1); });
    o.range('lc', 'chosen: log π/π_ref', -5, 5, 0.1, 0.5, function (v) { return v.toFixed(1); });
    o.range('lr', 'rejected: log π/π_ref', -5, 5, 0.1, -0.5, function (v) { return v.toFixed(1); });
    o.range('beta', 'β', 0.01, 1, 0.01, 0.1, function (v) { return v.toFixed(2); });
    o.run = function () {
      var p = C.btProb(o.v.gap, 0), d = C.dpoLoss(o.v.beta, o.v.lc, o.v.lr), s = '', W = 480;
      var sig = []; for (var i = 0; i <= 80; i++) { var z = -4 + i / 10; sig.push([40 + i * 5, 90 - C.sigmoid(z) * 70]); }
      s += '<path class="axis" d="M40 20 V90 H440"/><path class="curve" d="' + poly(sig) + '"/><circle cx="' + (40 + (o.v.gap + 4) * 50) + '" cy="' + (90 - p * 70) + '" r="6" class="agent"/>' + tx(40, 108, 'r₁ − r₂ from −4 to 4', 'sm') + tx(440, 30, 'P(answer 1 preferred) = ' + (p * 100).toFixed(1) + '%', 'sm end');
      s += rc(40, 130, 120, 22, 'k3', 4) + tx(46, 146, 'chosen ' + fmt(o.v.lc, 1), 'sm') + rc(40, 160, 120, 22, 'k5', 4) + tx(46, 176, 'rejected ' + fmt(o.v.lr, 1), 'sm');
      s += tx(180, 150, 'margin β·(' + fmt(o.v.lc, 1) + ' − ' + fmt(o.v.lr, 1) + ') = ' + fmt(d.margin, 3), 'sm') + tx(180, 170, 'loss −log σ(margin) = ' + d.loss.toFixed(3), 'h') + tx(180, 190, 'gradient weight β·σ(−margin) = ' + d.gradScale.toFixed(3), 'sm');
      o.vis.innerHTML = svgW(W, 200, s);
      o.readout([['P(preferred)', (p * 100).toFixed(1) + '%'], ['DPO loss', d.loss.toFixed(3), 'hl'], ['implied P(chosen ≻ rejected)', (d.prob * 100).toFixed(1) + '%'], ['ln 2 (start of training)', '0.693']]);
      o.say(d.margin < 0 ? 'The policy currently prefers the <b>rejected</b> answer (relative to the reference): the loss is above ln 2 and the gradient is strong.' : d.prob > 0.95 ? 'The pair is learned: the gradient weight is tiny, so this pair barely affects training any more. Note that DPO only cares about the <i>difference</i> — both log-ratios can fall and the loss still improves, a known DPO quirk.' : 'The loss falls as the chosen answer gains probability relative to the rejected one, both measured against the reference model.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 19: GRPO group
  LABS.grpo = function (el) {
    var o = frame(el, 'One GRPO group, normalised', 'Eight answers sampled for one prompt. Click an answer to change its reward (1 correct, 0.5 right number in the wrong format, 0 wrong). Compare the advantages three methods would assign.');
    var rw = [1, 0, 0, 1, 1, 0, 0.5, 0], d = document.createElement('div');
    d.className = 'chips-row'; o.ctl.appendChild(d);
    o.select('mode', 'show advantages from', [['grpo', 'GRPO: (r − mean) / std'], ['drgrpo', 'Dr. GRPO: r − mean'], ['rloo', 'RLOO: r − mean of the others']], 'grpo');
    d.addEventListener('click', function (e) { var b = e.target.closest('[data-i]'); if (!b) return; var i = +b.getAttribute('data-i'); rw[i] = rw[i] === 1 ? 0 : rw[i] === 0 ? 0.5 : 1; o.run(); });
    o.run = function () {
      d.innerHTML = rw.map(function (v, i) { return '<button type="button" class="lb' + (v === 1 ? ' on' : '') + '" data-i="' + i + '">#' + (i + 1) + ' · ' + (v === 1 ? '✓' : v === 0.5 ? '½' : '✗') + '</button>'; }).join('');
      var A = C.groupAdvantages(rw, o.v.mode), G = C.groupAdvantages(rw, 'grpo'), s = '', mx = Math.max(1, Math.max.apply(null, A.map(Math.abs)));
      rw.forEach(function (v, i) {
        var y = 10 + i * 24, w = A[i] / mx * 150;
        s += tx(10, y + 14, '#' + (i + 1) + '  r = ' + v, 'sm') + '<path class="ln2" d="M240 ' + y + ' V' + (y + 20) + '"/>' + rc(w >= 0 ? 240 : 240 + w, y + 3, Math.abs(w), 14, A[i] > 0 ? 'k3' : A[i] < 0 ? 'k5' : 'bx', 3) + tx(w >= 0 ? 246 + w : 234 + w, y + 14, fmt(A[i], 2), 'sm' + (w >= 0 ? '' : ' end'));
      });
      o.vis.innerHTML = svgW(470, 206, s);
      var same = rw.every(function (v) { return v === rw[0]; });
      o.readout([['group mean reward', C.mean(rw).toFixed(3)], ['group std', C.std(rw).toFixed(3)], ['sum of advantages', fmt(A.reduce(function (a, b) { return a + b; }, 0), 3), 'hl'], ['GRPO advantage of a ✓', G[rw.indexOf(1)] != null && rw.indexOf(1) >= 0 ? fmt(G[rw.indexOf(1)], 2) : '—']]);
      o.say(same ? '<b>All rewards equal: every advantage is zero.</b> The prompt is too easy or too hard to teach anything; good pipelines drop such prompts (DAPO calls this dynamic sampling).' : o.v.mode === 'grpo' ? 'Dividing by the group’s std makes advantages large when a group is nearly unanimous: one ✓ among seven ✗ gets advantage ' + fmt(C.groupAdvantages([1, 0, 0, 0, 0, 0, 0, 0], 'grpo')[0], 2) + '. Dr. GRPO (Liu et al., 2025) argues this over-weights very easy and very hard prompts, and drops the division.' : o.v.mode === 'rloo' ? 'RLOO compares each answer with the average of the <i>other</i> seven, so an answer does not partly compete with itself. Its advantages are the Dr. GRPO ones scaled by k/(k−1) = 8/7.' : 'Without the std, the size of the advantage reflects how much better the answer was in reward units, whatever the prompt’s difficulty.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 20: bit-width search
  LABS.bitsearch = function (el) {
    var o = frame(el, 'An RL agent picks bit-widths for a CNN', 'Seven layers of a ResNet-like model (parameter counts on the right; sensitivities are made up for the toy). Each iteration the policy samples 8 configurations, scores them (accuracy, with a penalty beyond the budget), and nudges itself towards the better-than-average ones. Press run.');
    o.range('budget', 'budget: average bits per weight', 3, 6, 0.25, 4, function (v) { return v.toFixed(2); });
    o.range('iters', 'iterations', 10, 400, 10, 250);
    var bs = o.buttons([['run', 'run search'], ['seed', 'new seed']]), seed = 9, res = null;
    bs.addEventListener('click', function (e) { var b = e.target.getAttribute('data-b'); if (!b) return; if (b === 'seed') seed++; res = C.bitSearch(o.v.budget, o.v.iters, seed); o.run(true); });
    o.run = function (fresh) {
      if (!fresh || !res) res = C.bitSearch(o.v.budget, o.v.iters, seed);
      var B = Math.floor(o.v.budget), uni = C.bitEval(new Array(7).fill(B), o.v.budget), ev = res.greedyEval, s = '';
      C.BIT_LAYERS.forEach(function (L, i) {
        var y = 10 + i * 26, b = res.greedy[i];
        s += tx(10, y + 15, L.name, 'sm') + C.BIT_CHOICES.map(function (c, j) { return rc(80 + j * 34, y + 2, 30, 18, c === b ? 'acb' : 'bk', 3) + tx(95 + j * 34, y + 15, String(c), 'sm mid'); }).join('');
        s += rc(300, y + 4, 120 * res.probs[i][C.BIT_CHOICES.indexOf(b)], 12, 'k6', 2) + tx(430, y + 15, (L.k >= 1000 ? (L.k / 1000).toFixed(1) + 'M' : L.k + 'k'), 'sm');
      });
      s += tx(300, 200, 'bar: policy’s confidence', 'sm');
      o.vis.innerHTML = svgW(470, 206, s) + chart([{ ys: res.hist, cls: 'curve' }], { W: 460, H: 110, lo: Math.min.apply(null, res.hist), hi: Math.max.apply(null, res.hist) + 0.5, xlab: 'iterations: mean reward of the 8 samples' });
      o.readout([['found: accuracy', ev.acc.toFixed(2) + '%', 'hl'], ['found: avg bits', ev.avgBits.toFixed(2)], ['uniform ' + B + '-bit', uni.acc.toFixed(2) + '%'], ['FP32 reference', '76.1%']]);
      o.say(ev.over ? 'The best configuration so far is over budget — run more iterations.' : 'The agent keeps the tiny, sensitive <b>conv1</b> and <b>fc</b> layers at high precision and squeezes the big middle blocks, beating uniform ' + B + '-bit by <b>' + (ev.acc - uni.acc).toFixed(2) + ' points</b> at ' + ev.avgBits.toFixed(2) + ' bits per weight. In real HAQ each “score” is a short quantisation-aware fine-tune plus an evaluation, so the search budget is hours of GPU time — and the reward can include measured latency or energy on the target hardware.');
    };
    o.run();
  };

  // ---------------------------------------------------------------- Step 21: seeds
  LABS.seeds = function (el) {
    var o = frame(el, 'How many seeds?', 'Algorithm A is genuinely better than B (true level 0.80 vs 0.74), but each run can also collapse (18% of the time). Draw n runs of each and compare summaries. Intervals are 95% bootstrap intervals.');
    o.range('n', 'runs per algorithm', 2, 30, 1, 5);
    o.select('stat', 'summary', [['mean', 'mean'], ['median', 'median'], ['iqm', 'interquartile mean (IQM)']], 'iqm');
    var bs = o.buttons([['draw', 'draw new runs']]), trial = 1;
    bs.addEventListener('click', function () { trial++; o.run(); });
    o.run = function () {
      var a = C.seedScores(0.8, o.v.n, trial * 2), b = C.seedScores(0.74, o.v.n, trial * 2 + 1), f = o.v.stat === 'mean' ? C.mean : o.v.stat === 'median' ? C.median : C.iqm;
      var fa = f(a), fb = f(b), ca = C.bootstrapCI(a, f, 1000, 3), cb = C.bootstrapCI(b, f, 1000, 4), s = '', x = function (v) { return 30 + v * 420; };
      s += '<path class="axis" d="M30 190 H450"/>' + [0, 0.25, 0.5, 0.75, 1].map(function (v) { return tx(x(v), 204, v.toFixed(2), 'sm mid'); }).join('');
      a.forEach(function (v, i) { s += '<circle cx="' + x(v) + '" cy="' + (40 + (i % 5) * 6) + '" r="4" class="tok" style="opacity:.6"/>'; });
      b.forEach(function (v, i) { s += '<circle cx="' + x(v) + '" cy="' + (120 + (i % 5) * 6) + '" r="4" class="f1" style="opacity:.6"/>'; });
      s += '<path class="ac" style="stroke-width:3" d="M' + x(ca[0]) + ' 80 H' + x(ca[1]) + '"/>' + '<path class="curve2" style="stroke-width:3" d="M' + x(cb[0]) + ' 160 H' + x(cb[1]) + '"/>';
      s += '<path class="ac" d="M' + x(fa) + ' 70 V90"/><path class="curve2" d="M' + x(fb) + ' 150 V170"/>' + tx(30, 22, 'A (true level 0.80)', 'sm acc') + tx(30, 108, 'B (true level 0.74)', 'sm t1');
      o.vis.innerHTML = svgW(470, 210, s);
      var overlap = !(ca[0] > cb[1] || cb[0] > ca[1]);
      var SN = { mean: 'mean', median: 'median', iqm: 'IQM' }[o.v.stat];
      o.readout([['A · ' + SN, fa.toFixed(3)], ['B · ' + SN, fb.toFixed(3)], ['intervals overlap?', overlap ? 'yes — inconclusive' : 'no', overlap ? '' : 'hl'], ['verdict', fa > fb ? 'A looks better' : 'B looks better (wrong!)']]);
      o.say(o.v.n < 5 ? 'With ' + o.v.n + ' runs, press <b>draw new runs</b> a few times: the “winner” flips. Many published RL comparisons used 3–5 seeds (Henderson et al., 2018).' : 'The mean is dragged around by collapsed runs; the median ignores everything but the middle; the IQM — the mean of the middle 50% — is the robust compromise recommended by Agarwal et al. (2021). Keep drawing: how often does the interval exclude the wrong answer?');
    };
    o.run();
  };

  function boot() {
    document.querySelectorAll('.lab[data-lab]').forEach(function (el) {
      var f = LABS[el.getAttribute('data-lab')];
      if (f) { try { f(el); } catch (e) { el.innerHTML = '<p class="lab-d">Lab failed to start: ' + esc(e.message) + '</p>'; } }
    });
  }
  window.RLLabs = LABS;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
