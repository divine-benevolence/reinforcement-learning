/* ==========================================================================
   Reinforcement Learning — figure plates (SVG, theme-aware through CSS vars).
   <div class="fig" data-fig="NAME"></div> is drawn by F[NAME](el).
   Every number a figure shows is computed by rl-core.js (window.RLC), the same
   code tools/test_labs.js checks against the pages.
   Figures with clickable parts write their explanation into a .fig-note.
   ========================================================================== */
(function () {
  'use strict';
  var RL = window.RL || { base: '' };
  var C = window.RLC;
  var F = {};
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function svg(w, h, inner, label) { return '<svg class="fg" viewBox="0 0 ' + w + ' ' + h + '" width="' + w + '" role="img" aria-label="' + esc(label || '') + '">' + inner + '</svg>'; }
  function t(x, y, s, c) { return '<text x="' + x + '" y="' + y + '"' + (c ? ' class="' + c + '"' : '') + '>' + esc(s) + '</text>'; }
  function r(x, y, w, h, c, rx) { return '<rect x="' + x + '" y="' + y + '" width="' + Math.max(0, w) + '" height="' + Math.max(0, h) + '" rx="' + (rx == null ? 4 : rx) + '" class="' + (c || 'bx') + '"/>'; }
  function p(d, c) { return '<path d="' + d + '" class="' + (c || 'ln') + '"/>'; }
  function circ(x, y, rr, c) { return '<circle cx="' + x + '" cy="' + y + '" r="' + rr + '" class="' + (c || 'bx') + '"/>'; }
  function arrow(x1, y1, x2, y2, c) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = 6, ac = (c || '').indexOf('ac') !== -1;
    var h = 'M' + x2 + ' ' + y2 + ' L' + (x2 - s * Math.cos(a - .45)) + ' ' + (y2 - s * Math.sin(a - .45)) + ' L' + (x2 - s * Math.cos(a + .45)) + ' ' + (y2 - s * Math.sin(a + .45)) + 'Z';
    return '<path d="M' + x1 + ' ' + y1 + ' L' + x2 + ' ' + y2 + '" class="' + (c || 'ln') + '"/><path d="' + h + '" style="fill:' + (ac ? 'var(--acc)' : 'var(--ink-3)') + '"/>';
  }
  function curveArrow(x1, y1, x2, y2, bend, c) {
    var mx = (x1 + x2) / 2, my = (y1 + y2) / 2, dx = x2 - x1, dy = y2 - y1, L = Math.sqrt(dx * dx + dy * dy) || 1;
    var cx = mx - dy / L * bend, cy = my + dx / L * bend, a = Math.atan2(y2 - cy, x2 - cx), s = 6, ac = (c || '').indexOf('ac') !== -1;
    var h = 'M' + x2 + ' ' + y2 + ' L' + (x2 - s * Math.cos(a - .45)) + ' ' + (y2 - s * Math.sin(a - .45)) + ' L' + (x2 - s * Math.cos(a + .45)) + ' ' + (y2 - s * Math.sin(a + .45)) + 'Z';
    return '<path d="M' + x1 + ' ' + y1 + ' Q' + cx + ' ' + cy + ' ' + x2 + ' ' + y2 + '" class="' + (c || 'ln') + '"/><path d="' + h + '" style="fill:' + (ac ? 'var(--acc)' : 'var(--ink-3)') + '"/>';
  }
  function box(x, y, w, h, title, sub, k, key) {
    return '<g class="hot" data-k="' + (key || '') + '">' + r(x, y, w, h, k || 'bx', 6) + t(x + w / 2, y + h / 2 - (sub ? 3 : -4), title, 'h mid') + (sub ? t(x + w / 2, y + h / 2 + 12, sub, 'sm mid') : '') + '</g>';
  }
  function note(el, html) { var n = el.querySelector('.fig-note'); if (!n) { n = document.createElement('div'); n.className = 'fig-note'; el.appendChild(n); } n.innerHTML = html; }
  function hot(el, notes, intro) {
    note(el, intro || 'Click a block to see what it is.');
    el.querySelectorAll('.hot').forEach(function (g) {
      g.setAttribute('tabindex', '0');
      var go = function () { el.querySelectorAll('.hot.on').forEach(function (x) { x.classList.remove('on'); }); g.classList.add('on'); var k = g.getAttribute('data-k'); if (notes[k]) note(el, notes[k]); };
      g.addEventListener('click', go); g.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
    });
  }
  function link(ch, txt) { return ' <a href="' + RL.base + '/' + ch + '.html">' + (txt || 'Read the chapter →') + '</a>'; }
  function ctl(el, html) { var d = document.createElement('div'); d.className = 'fig-ctl'; d.innerHTML = html; el.appendChild(d); return d; }
  function fx(v, d) { return (v >= 0 ? '' : '−') + Math.abs(v).toFixed(d == null ? 2 : d); }
  function poly(pts) { return pts.map(function (q, i) { return (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1); }).join(' '); }
  // Plot frame: returns {x(v), y(v), axes} for a box at (x0,y0,w,h) with data ranges
  function plot(x0, y0, w, h, xr, yr) {
    var o = { x: function (v) { return x0 + (v - xr[0]) / (xr[1] - xr[0]) * w; }, y: function (v) { return y0 + h - (v - yr[0]) / (yr[1] - yr[0]) * h; } };
    o.axes = '<path class="axis" d="M' + x0 + ' ' + y0 + ' V' + (y0 + h) + ' H' + (x0 + w) + '"/>';
    return o;
  }

  // ============================================================== gridworld drawing (shared)
  var ARW = { 0: [0, -1], 1: [1, 0], 2: [0, 1], 3: [-1, 0] };
  function heat(v) {   // value → fill
    if (!v) return '';
    var a = Math.min(0.5, Math.abs(v) * 0.45 + 0.05);
    return '<rect class="vheat" style="fill:var(' + (v > 0 ? '--c3' : '--c5') + ');fill-opacity:' + a.toFixed(2) + '"';
  }
  function drawGrid(g, o) {
    o = o || {};
    var cs = o.cs || 56, s = '', i;
    for (i = 0; i < g.n; i++) {
      var x = (i % g.w) * cs, y = Math.floor(i / g.w) * cs, k = g.kind[i];
      s += '<rect x="' + (x + 1) + '" y="' + (y + 1) + '" width="' + (cs - 2) + '" height="' + (cs - 2) + '" rx="5" class="cell ' + (k === 'empty' ? '' : k) + (i === g.start ? ' start' : '') + '" data-i="' + i + '"/>';
      if (o.V && k !== 'wall' && !C.gridTerminal(g, i) && o.V[i]) s += heat(o.V[i]) + ' x="' + (x + 4) + '" y="' + (y + 4) + '" width="' + (cs - 8) + '" height="' + (cs - 8) + '" rx="4"/>';
      if (o.Q && k !== 'wall' && !C.gridTerminal(g, i)) {
        var cx = x + cs / 2, cy = y + cs / 2, m = 4, corners = [[x + m, y + m], [x + cs - m, y + m], [x + cs - m, y + cs - m], [x + m, y + cs - m]];
        for (var a = 0; a < 4; a++) {
          var c1 = corners[a === 0 ? 0 : a === 1 ? 1 : a === 2 ? 2 : 3], c2 = corners[a === 0 ? 1 : a === 1 ? 2 : a === 2 ? 3 : 0], q = o.Q[i][a];
          if (q) s += '<path class="vheat" d="M' + cx + ' ' + cy + ' L' + c1[0] + ' ' + c1[1] + ' L' + c2[0] + ' ' + c2[1] + 'Z" style="fill:var(' + (q > 0 ? '--c3' : '--c5') + ');fill-opacity:' + Math.min(0.6, Math.abs(q) * 0.55 + 0.05).toFixed(2) + '"/>';
        }
        s += '<path d="M' + (x + m) + ' ' + (y + m) + ' L' + (x + cs - m) + ' ' + (y + cs - m) + ' M' + (x + cs - m) + ' ' + (y + m) + ' L' + (x + m) + ' ' + (y + cs - m) + '" class="ln2"/>';
      }
      if (k === 'goal') s += t(x + cs / 2, y + cs / 2 + 6, '★', 'lg mid');
      if (k === 'pit') s += t(x + cs / 2, y + cs / 2 + 4, '−1', 'h mid');
      if (o.nums && o.V && k !== 'wall' && !C.gridTerminal(g, i)) s += t(x + cs - 5, y + cs - 6, o.V[i].toFixed(2), 'sm end');
      if (o.pi && k !== 'wall' && !C.gridTerminal(g, i)) {
        var ap = o.pi(i);
        if (ap != null && ap >= 0) {
          var d = ARW[ap], ax = x + cs / 2, ay = y + cs / 2 - (o.nums ? 4 : 0), L = cs * 0.2;
          s += '<path class="parrow" d="M' + (ax - d[0] * L) + ' ' + (ay - d[1] * L) + ' L' + (ax + d[0] * L) + ' ' + (ay + d[1] * L) + ' M' + (ax + d[0] * L - d[1] * 5 - d[0] * 5) + ' ' + (ay + d[1] * L + d[0] * 5 - d[1] * 5) + ' L' + (ax + d[0] * L) + ' ' + (ay + d[1] * L) + ' L' + (ax + d[0] * L + d[1] * 5 - d[0] * 5) + ' ' + (ay + d[1] * L - d[0] * 5 - d[1] * 5) + '"/>';
        }
      }
    }
    if (o.trail && o.trail.length > 1) s += '<path class="trail" d="' + poly(o.trail.map(function (st) { return [(st % g.w) * cs + cs / 2, Math.floor(st / g.w) * cs + cs / 2]; })) + '"/>';
    if (o.agent != null) s += circ((o.agent % g.w) * cs + cs / 2, Math.floor(o.agent / g.w) * cs + cs / 2, cs * 0.2, 'agent');
    if (o.labelStart) s += t((g.start % g.w) * cs + 6, Math.floor(g.start / g.w) * cs + 14, 'start', 'sm');
    return { svg: s, W: g.w * cs, H: g.h * cs, cs: cs };
  }

  // ============================================================== HOME: a Q-learning agent learning live
  F.hero = function (el) {
    var spec = JSON.parse(JSON.stringify(C.HOME_GRID)), g = C.grid(spec), seed = 1, opts = { alpha: 0.5, gamma: 0.9, eps: 0.1 };
    var ag = C.QAgent(g, opts, seed), last = null, running = false, speed = 2, acc = 0, prevT = 0, lastEp = null;
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var SPEEDS = [[1, 520], [1, 160], [1, 45], [6, 16], [60, 16]];   // [steps per tick, ms per tick]
    el.innerHTML = '<div class="gl-wrap"><div class="gl-top"><span>live · tabular Q-learning · nothing is scripted</span><b class="gl-ep">episode 0</b></div><div class="gl"><div class="gl-board"></div><div class="gl-side">' +
      '<div class="gl-btns"><button type="button" class="lb on" data-a="play">❚❚ pause</button><button type="button" class="lb" data-a="step">step</button><button type="button" class="lb" data-a="ff">+50 episodes</button><button type="button" class="lb" data-a="reset">forget</button></div>' +
      '<label><span class="row"><span>speed</span><output class="o-sp"></output></span><input type="range" min="0" max="4" step="1" value="2" data-r="speed"></label>' +
      '<label><span class="row"><span>ε (explore)</span><output class="o-eps"></output></span><input type="range" min="0" max="0.5" step="0.05" value="0.1" data-r="eps"></label>' +
      '<label><span class="row"><span>γ (patience)</span><output class="o-g"></output></span><input type="range" min="0.5" max="0.99" step="0.01" value="0.9" data-r="gamma"></label>' +
      '<label class="row" style="flex-direction:row;justify-content:space-between"><span>slippery floor (20%)</span><input type="checkbox" data-r="slip"></label>' +
      '<div class="gl-stat"><div><b class="s-ep">0</b><span>episodes</span></div><div><b class="s-t">0</b><span>steps now</span></div><div><b class="s-G">—</b><span>last return</span></div><div><b class="s-V">0.00</b><span>V(start)</span></div></div>' +
      '<div class="gl-curve"></div></div></div><div class="gl-info"></div></div>';
    var board = el.querySelector('.gl-board'), info = el.querySelector('.gl-info'), curve = el.querySelector('.gl-curve');
    var playBtn = el.querySelector('[data-a="play"]');
    function V() { return ag.V(); }
    function draw() {
      var Vs = V(), any = Vs.some(function (v) { return v !== 0; });
      var d = drawGrid(g, { cs: 56, V: Vs, nums: true, pi: function (i) { var q = ag.Q[i]; return q.some(function (v) { return v !== 0; }) ? C.argmax(q) : -1; }, trail: ag.path(), agent: ag.state(), labelStart: true });
      board.innerHTML = svg(d.W, d.H, d.svg, 'A gridworld: the agent learns to reach the star');
      board.querySelector('svg').removeAttribute('width');
      el.querySelector('.gl-ep').textContent = 'episode ' + ag.episodes();
      el.querySelector('.s-ep').textContent = ag.episodes();
      el.querySelector('.s-t').textContent = ag.path().length - 1;
      el.querySelector('.s-G').textContent = ag.returns.length ? ag.returns[ag.returns.length - 1].toFixed(3) : '—';
      el.querySelector('.s-V').textContent = Vs[g.start].toFixed(3);
      var R = ag.returns.slice(-80), W = 200, H = 54;
      var cv = '<path class="axis" d="M0 ' + (H - 1) + ' H' + W + '"/>';
      if (R.length > 1) {
        var sm = C.smooth(R, 0.8), lo = Math.min(-1, Math.min.apply(null, R)), hi = 1;
        var px = function (k) { return k / (R.length - 1) * W; }, py = function (v) { return H - 3 - (v - lo) / (hi - lo) * (H - 6); };
        cv += '<path class="curve2" style="opacity:.35" d="' + poly(R.map(function (v, k) { return [px(k), py(v)]; })) + '"/><path class="curve" d="' + poly(sm.map(function (v, k) { return [px(k), py(v)]; })) + '"/>';
        var best = Math.pow(opts.gamma, 9);
        if (!spec.slip) cv += '<path class="ln2 dash" d="M0 ' + py(best) + ' H' + W + '"/>';
      }
      curve.innerHTML = '<svg class="fg" viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">' + cv + '</svg>';
      if (!any && !last) info.innerHTML = '<span class="di-k">what you are watching</span><br>The orange dot is an <b>agent</b>. It knows nothing: not where the ★ is, not what walls are. Each move it gets a <b>reward</b> — +1 at the ★, −1 in the pit, 0 otherwise — and it keeps a table of how good each move looks. Green squares are what it has learned so far. Press <b>step</b> to go one move at a time, or let it run.';
    }
    var NAMES = ['up', 'right', 'down', 'left'];
    function cellName(i) { return '(' + (i % g.w) + ',' + Math.floor(i / g.w) + ')'; }
    function explain(x) {
      if (!x) return;
      var q = ag.Q[x.s][x.a], what = x.r > 0 ? 'reached the <b>★</b> and got <b>+1</b>' : x.r < 0 ? 'fell in the <b>pit</b> and got <b>−1</b>' : 'moved ' + NAMES[x.a] + ' to ' + cellName(x.s2) + ', reward <b>0</b>';
      var surpr = Math.abs(x.td) < 0.005 ? 'No surprise (TD error ≈ 0), so nothing changed.' : 'That was a <b>' + (x.td > 0 ? 'pleasant' : 'unpleasant') + ' surprise</b> (TD error ' + fx(x.td) + '), so the score for “' + NAMES[x.a] + ' from ' + cellName(x.s) + '” moved to <b>' + q.toFixed(3) + '</b>.';
      info.innerHTML = '<span class="di-k">last move · episode ' + (ag.episodes() + (x.ended ? 0 : 1)) + '</span><br>From ' + cellName(x.s) + ' the agent ' + what + '. ' + surpr +
        (x.ended ? (x.done ? ' Episode over — back to start.' : ' Out of time — back to start.') : '') +
        (ag.episodes() > 30 && !spec.slip && Math.abs(V()[g.start] - Math.pow(opts.gamma, 9)) < 0.01 ? ' <b>It has converged:</b> V(start) = γ⁹ = ' + Math.pow(opts.gamma, 9).toFixed(3) + ', the value of the 10-step shortest path.' : '');
    }
    function tick(n) { for (var k = 0; k < n; k++) last = ag.step(); explain(last); draw(); }
    function loop(ts) {
      if (!running) return;
      var sp = SPEEDS[speed];
      if (ts - prevT >= sp[1]) { prevT = ts; tick(sp[0]); }
      requestAnimationFrame(loop);
    }
    function setRun(on) { running = on; playBtn.textContent = on ? '❚❚ pause' : '▶ play'; playBtn.classList.toggle('on', on); if (on) requestAnimationFrame(loop); }
    function rebuild(keepQ) {
      var oldQ = ag.Q; g = C.grid(spec); ag = C.QAgent(g, opts, ++seed);
      if (keepQ) for (var i = 0; i < g.n; i++) for (var a = 0; a < 4; a++) ag.Q[i][a] = oldQ[i][a];
      last = null; draw();
    }
    el.addEventListener('click', function (e) {
      var b = e.target.closest('[data-a]');
      if (b) {
        var a = b.getAttribute('data-a');
        if (a === 'play') setRun(!running);
        else if (a === 'step') { setRun(false); tick(1); }
        else if (a === 'ff') { ag.runEpisodes(50); last = null; draw(); info.innerHTML = '<span class="di-k">fast-forward</span><br>Fifty more episodes in an instant. Look at the green: value has flowed backwards from the ★ along the path, one step per visit — that is the <b>Bellman equation</b> at work. V(start) is now <b>' + V()[g.start].toFixed(3) + '</b>.'; }
        else if (a === 'reset') { spec = JSON.parse(JSON.stringify(C.HOME_GRID)); el.querySelector('[data-r="slip"]').checked = false; rebuild(false); }
        return;
      }
      var c = e.target.closest('rect.cell');
      if (c) {
        var i = +c.getAttribute('data-i'), xy = [i % g.w, Math.floor(i / g.w)], key = function (L) { return L.findIndex(function (q) { return q[0] === xy[0] && q[1] === xy[1]; }); };
        if (i === g.start || g.kind[i] === 'goal') return;
        var wi = key(spec.walls), pi = key(spec.pits);
        if (wi >= 0) { spec.walls.splice(wi, 1); spec.pits.push(xy); }
        else if (pi >= 0) spec.pits.splice(pi, 1);
        else spec.walls.push(xy);
        rebuild(true);
        info.innerHTML = '<span class="di-k">you changed the world</span><br>The agent keeps its old table, so for a while it will act on stale beliefs — then the new rewards correct them. Click a square again to cycle wall → pit → floor.';
      }
    });
    el.addEventListener('input', function (e) {
      var k = e.target.getAttribute('data-r'); if (!k) return;
      if (k === 'speed') speed = +e.target.value;
      if (k === 'eps') { opts.eps = +e.target.value; ag.opts.eps = opts.eps; }
      if (k === 'gamma') { opts.gamma = +e.target.value; ag.opts.gamma = opts.gamma; }
      if (k === 'slip') { spec.slip = e.target.checked ? 0.2 : 0; rebuild(true); }
      outs();
    });
    function outs() { el.querySelector('.o-sp').textContent = ['slow', 'calm', 'brisk', 'fast', 'blur'][speed]; el.querySelector('.o-eps').textContent = opts.eps.toFixed(2); el.querySelector('.o-g').textContent = opts.gamma.toFixed(2); }
    outs(); draw();
    if (reduce) setRun(false);
    else if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (es) { es.forEach(function (en) { if (en.isIntersecting && lastEp === null) { lastEp = 0; setRun(true); } else if (!en.isIntersecting && running) setRun(false); }); }, { threshold: 0.3 });
      io.observe(el); playBtn.textContent = '▶ play'; playBtn.classList.remove('on');
    } else setRun(true);
  };

  // ============================================================== Step 1: the loop
  F.loop = function (el) {
    var W = 640, H = 250, s = '';
    s += box(40, 80, 150, 80, 'Agent', 'the learner · picks actions', 'k1', 'agent');
    s += box(450, 80, 150, 80, 'Environment', 'everything else', 'k3', 'env');
    s += '<g class="hot" data-k="action">' + p('M190 100 C 280 40, 360 40, 450 100', 'ac') + t(320, 46, 'action  Aₜ', 'h mid') + '</g>';
    s += '<path d="M444 96 l7 5 l-9 2z" style="fill:var(--acc)"/>';
    s += '<g class="hot" data-k="state">' + p('M450 140 C 360 200, 280 200, 190 140', 'ln') + t(320, 205, 'state  Sₜ₊₁', 'h mid') + '</g>';
    s += '<path d="M196 144 l-8 -5 l2 9z" style="fill:var(--ink-3)"/>';
    s += '<g class="hot" data-k="reward">' + p('M450 152 C 360 232, 280 232, 190 152', 'ln dash') + t(320, 240, 'reward  Rₜ₊₁  (a number)', 'h mid acc') + '</g>';
    s += '<circle r="5" class="flowdot"><animateMotion dur="4s" repeatCount="indefinite" path="M190 100 C 280 40, 360 40, 450 100 L450 140 C 360 200, 280 200, 190 140 Z"/></circle>';
    s += t(320, 128, 't = 0, 1, 2, …', 'sm mid') + t(320, 142, 'one trip round = one time step', 'sm mid');
    el.innerHTML = svg(W, H, s, 'The agent–environment loop');
    hot(el, {
      agent: '<b>The agent</b> is the thing that learns and decides. In a robot it is the controller; in an LLM it is the model itself. Its only job: choose actions that collect as much reward as possible over time.',
      env: '<b>The environment</b> is everything the agent cannot directly control: the physics of the world, a game, a user — or, for an LLM, the prompt and whatever grades the answer.',
      action: '<b>The action</b> is the agent’s choice: a joystick direction, motor torques, the next token. Actions change what happens next — which is why RL data is not independent like a supervised dataset.',
      state: '<b>What the agent sees next</b> — the situation after its action. Step 2 makes this precise.',
      reward: '<b>The reward</b> is a single number: a score for what just happened. It says <i>how good</i>, never <i>what would have been right</i>.'
    }, 'Click a part of the loop. The dot is one round trip: act, then see what happened and how good it was.');
  };

  // supervised vs RL: instructive vs evaluative feedback
  F.feedback = function (el) {
    var W = 660, H = 230, s = '';
    function panel(x, k, title, sub) { return r(x, 10, 200, 210, 'bk', 10) + t(x + 100, 32, title, 'h mid') + t(x + 100, 48, sub, 'sm mid') + (k ? '' : ''); }
    s += panel(10, 1, 'Supervised learning', 'feedback = the right answer');
    s += r(40, 66, 60, 60, 'k1', 6) + t(70, 101, 'image', 'sm mid') + arrow(104, 96, 132, 96) + r(136, 78, 54, 36, 'bx', 6) + t(163, 100, '“cat”', 'h mid');
    s += t(110, 150, 'label tells you exactly', 'sm mid') + t(110, 164, 'what you should have said', 'sm mid') + t(110, 190, 'instructive', 'h mid t1');
    s += panel(230, 0, 'Unsupervised learning', 'no feedback at all');
    for (var i = 0; i < 14; i++) { var cx = 270 + (i % 7) * 18 + (i > 6 ? 8 : 0), cy = 80 + (i > 6 ? 40 : 0) + ((i * 37) % 13); s += circ(cx, cy, 5, i > 6 ? 'k2' : 'k5'); }
    s += t(330, 150, 'find structure in the data:', 'sm mid') + t(330, 164, 'clusters, compressions', 'sm mid') + t(330, 190, 'no teacher', 'h mid t2');
    s += panel(450, 0, 'Reinforcement learning', 'feedback = a score');
    s += r(470, 70, 60, 50, 'k1', 6) + t(500, 99, 'act', 'sm mid') + arrow(534, 95, 562, 95, 'ac') + r(566, 74, 66, 42, 'acb', 6) + t(599, 100, '+3', 'lg mid');
    s += t(550, 146, 'says how good, not what', 'sm mid') + t(550, 160, 'was right · often late ·', 'sm mid') + t(550, 174, 'your actions pick the data', 'sm mid') + t(550, 198, 'evaluative', 'h mid acc');
    el.innerHTML = svg(W, H, s, 'Three kinds of feedback');
    note(el, 'The difference that makes RL hard: a <b>label</b> tells you the right answer; a <b>reward</b> only grades the answer you gave. To find out whether another action would have scored better, you have to <b>try it</b>.');
  };

  // ============================================================== Step 2: a trajectory, unrolled
  F.traj = function (el) {
    var W = 680, H = 190, s = '', x = 14, seq = [['S₀', 'k1', 'state'], ['A₀', 'k6', 'action'], ['R₁', 'acb', 'reward'], ['S₁', 'k1', 'state'], ['A₁', 'k6', 'action'], ['R₂', 'acb', 'reward'], ['S₂', 'k1', 'state'], ['…', 'bx', ''], ['R_T', 'acb', 'reward'], ['S_T', 'k3', 'terminal']];
    seq.forEach(function (q, i) {
      var w = q[0] === '…' ? 30 : 52;
      s += '<g class="hot" data-k="' + q[2] + '">' + r(x, 40, w, 40, q[1], 8) + t(x + w / 2, 65, q[0], 'h mid') + '</g>';
      if (i < seq.length - 1) s += arrow(x + w + 2, 60, x + w + 13, 60);
      x += w + 16;
    });
    s += p('M14 98 H' + (x - 16), 'ln2') + t(14, 114, 'time step t = 0', 'sm') + t(x - 16, 114, 't = T (episode ends)', 'sm end');
    s += r(14, 132, x - 30, 44, 'bk', 8) + t(28, 150, 'trajectory τ = (S₀, A₀, R₁, S₁, A₁, R₂, …, S_T)', 'h') + t(28, 166, 'one episode = one trajectory from a start state to a terminal state', 'sm');
    el.innerHTML = svg(W, H, s, 'A trajectory: states, actions and rewards in time order');
    hot(el, {
      state: '<b>A state Sₜ</b> describes the situation at time t. The <b>Markov property</b> asks that it contains everything that matters for what happens next — the past adds nothing once you know Sₜ.',
      action: '<b>An action Aₜ</b> is chosen after seeing Sₜ.',
      reward: '<b>A reward Rₜ₊₁</b> arrives together with the next state. The index is t+1 because it is the consequence of acting at t.',
      terminal: '<b>A terminal state</b> ends the episode: the ★ is reached, the robot falls, the LLM emits its end-of-sequence token.'
    }, 'Click a tile. Reading left to right is exactly the order the Gymnasium loop produces them in.');
  };

  // the recycling robot (Sutton & Barto, Example 3.3) — a two-state MDP
  F.mdp = function (el) {
    var W = 660, H = 300, s = '';
    s += circ(170, 150, 52, 'k3') + t(170, 146, 'high', 'lg mid') + t(170, 164, 'battery', 'sm mid');
    s += circ(490, 150, 52, 'k5') + t(490, 146, 'low', 'lg mid') + t(490, 164, 'battery', 'sm mid');
    // high: search -> high (α) / low (1-α); wait -> high
    s += '<g class="hot" data-k="hsearch">' + circ(330, 70, 9, 'acb') + t(330, 52, 'search', 'h mid') + curveArrow(205, 112, 322, 72, 18, 'ln') + curveArrow(338, 72, 450, 112, 18, 'ln') + t(400, 76, '1−α, r_search', 'sm') + curveArrow(326, 79, 210, 128, -6, 'ln dash') + t(232, 108, 'α', 'sm') + '</g>';
    s += '<g class="hot" data-k="hwait">' + circ(70, 150, 9, 'acb') + t(48, 128, 'wait', 'h mid') + curveArrow(118, 140, 78, 146, -10, 'ln') + curveArrow(78, 158, 118, 166, -10, 'ln') + t(52, 186, '1, r_wait', 'sm') + '</g>';
    // low: search -> low (β) / high with -3 (1-β); wait -> low; recharge -> high
    s += '<g class="hot" data-k="lsearch">' + circ(590, 150, 9, 'acb') + t(610, 128, 'search', 'h mid') + curveArrow(540, 140, 582, 146, 10, 'ln') + curveArrow(582, 158, 540, 168, 10, 'ln') + t(560, 192, 'β, r_search', 'sm') + '</g>';
    s += '<g class="hot" data-k="rescue">' + curveArrow(586, 162, 200, 194, -175, 'ln dash') + t(400, 290, '1−β: battery dies → rescued, r = −3', 'sm mid acc') + '</g>';
    s += '<g class="hot" data-k="lwait">' + circ(490, 250, 9, 'acb') + t(520, 254, 'wait', 'h') + curveArrow(482, 205, 484, 244, -10, 'ln') + curveArrow(496, 244, 498, 205, -10, 'ln') + '</g>';
    s += '<g class="hot" data-k="recharge">' + circ(330, 210, 9, 'acb') + t(330, 236, 'recharge', 'h mid') + curveArrow(446, 178, 338, 212, -14, 'ln') + curveArrow(322, 208, 216, 180, -14, 'ln') + t(250, 216, '1, 0', 'sm') + '</g>';
    el.innerHTML = svg(W, H, s, 'The recycling robot MDP');
    hot(el, {
      hsearch: '<b>Search with a high battery.</b> Collect cans (reward r_search). With probability α the battery stays high; with 1−α it drops to low. The randomness is part of the environment — the <b>transition probabilities</b>.',
      hwait: '<b>Wait with a high battery.</b> Stay put and hope someone brings a can (r_wait &lt; r_search). The battery stays high.',
      lsearch: '<b>Search with a low battery.</b> Risky: with probability β it finishes fine (stays low)…',
      rescue: '<b>…but with 1−β the battery dies.</b> A human must rescue it: reward −3 and it is put back on the charger (high).',
      lwait: '<b>Wait with a low battery.</b> Safe but slow.',
      recharge: '<b>Recharge.</b> Only allowed when low. Goes back to high, reward 0. Whether recharging is wise depends on α, β and the rewards — that trade-off is exactly what an MDP lets you compute.'
    }, 'An MDP is just this: states (circles), actions (dots), and for each action the probabilities of where you land and what reward you get. Click an action.');
  };

  // ============================================================== Step 3: discount
  F.discount = function (el) {
    var W = 660, H = 240, s = '', rows = [[0.5, 'k5'], [0.9, 'k1'], [0.99, 'k3']], N = 40, bw = 12;
    rows.forEach(function (row, j) {
      var y0 = 20 + j * 72, g = row[0];
      s += t(10, y0 + 28, 'γ = ' + g, 'h') + t(10, y0 + 44, 'horizon ≈ ' + Math.round(C.horizon(g)), 'sm');
      for (var k = 0; k < N; k++) { var h = Math.pow(g, k) * 52; s += r(110 + k * (bw + 1.6), y0 + 56 - h, bw, h, row[1], 1.5); }
      var hz = Math.min(N, C.horizon(g)); s += p('M' + (110 + hz * (bw + 1.6)) + ' ' + (y0 + 2) + ' V' + (y0 + 58), 'ac dash');
    });
    s += t(110, 232, 'reward k steps in the future is multiplied by γᵏ  →', 'sm');
    el.innerHTML = svg(W, H, s, 'How much a future reward counts for three discount factors');
    note(el, 'Each bar is γᵏ: what a reward k steps away is worth today. With γ = 0.5 the agent barely looks two steps ahead; with γ = 0.99 rewards 100 steps away still count a third (0.99¹⁰⁰ ≈ 0.37). The dashed line marks the <b>effective horizon</b> 1/(1−γ).');
  };

  // ============================================================== Step 4: values and policies on the home grid
  F.values = function (el) {
    var mode = 'V', slip = 0;
    function draw() {
      var g = C.grid(Object.assign({}, C.HOME_GRID, { slip: slip })), vi = C.valueIteration(g, 0.9);
      var Q = [], i; for (i = 0; i < g.n; i++) Q.push(C.qFromV(g, vi.V, i, 0.9));
      var o = { cs: 54, labelStart: true };
      if (mode === 'V') { o.V = vi.V; o.nums = true; }
      if (mode === 'Q') o.Q = Q;
      if (mode === 'pi') { o.V = vi.V; o.pi = function (s) { return vi.pi[s]; }; o.trail = C.greedyPath(g, function (s) { return vi.pi[s]; }); }
      var d = drawGrid(g, o);
      el.querySelector('.vbox').innerHTML = svg(d.W, d.H, d.svg, 'Optimal values on the gridworld');
      var txt = {
        V: '<b>State values V*(s)</b> with γ = 0.9: how much reward you can expect from each square if you play perfectly from there. One step from the ★ is worth 1; every extra step multiplies by 0.9. The start is worth 0.9⁹ = ' + vi.V[g.start].toFixed(3) + '.',
        Q: '<b>Action values Q*(s, a)</b>: each square is cut into four triangles, one per action (up, right, down, left). Green = good, red = bad. Moving into the pit is the only red; bumping a wall just wastes a step.',
        pi: '<b>The greedy policy</b>: in every square, pick the action with the biggest Q. The line is the path it follows from the start: ' + (C.greedyPath(g, function (s) { return vi.pi[s]; }).length - 1) + ' moves.'
      }[mode];
      note(el, txt + (slip ? ' <b>Slippery floor on:</b> 20% of moves slide sideways, so squares beside the pit lose value and the best path keeps its distance.' : ''));
      el.querySelectorAll('[data-m]').forEach(function (b) { b.classList.toggle('on', b.getAttribute('data-m') === mode); });
    }
    el.innerHTML = '<div class="vbox"></div>';
    var c = ctl(el, '<button class="lb" data-m="V">V*(s)</button><button class="lb" data-m="Q">Q*(s,a)</button><button class="lb" data-m="pi">policy</button><label><input type="checkbox" class="slip"> slippery floor</label>');
    c.addEventListener('click', function (e) { var m = e.target.getAttribute('data-m'); if (m) { mode = m; draw(); } });
    c.querySelector('.slip').addEventListener('change', function (e) { slip = e.target.checked ? 0.2 : 0; draw(); });
    draw();
  };

  // ============================================================== Step 5: backup diagram and GPI
  F.backup = function (el) {
    var W = 660, H = 250, s = '';
    function tree(x0, title, sub, maxed) {
      var o = '' + t(x0, 18, title, 'h mid') + t(x0, 32, sub, 'sm mid');
      o += circ(x0, 56, 11, 'k1') + t(x0, 60, 's', 'sm mid');
      [-70, 0, 70].forEach(function (dx, i) {
        var ax = x0 + dx; o += p('M' + x0 + ' 67 L' + ax + ' 110', 'ln') + circ(ax, 114, 6, 'acf');
        if (i === 0) o += t(ax - 22, 96, 'π(a|s)', 'sm');
        [-22, 22].forEach(function (d2, j) { var sx = ax + d2; o += p('M' + ax + ' 120 L' + sx + ' 168', 'ln2') + circ(sx, 176, 9, 'k1') + t(sx, 180, "s'", 'sm mid'); if (i === 0 && j === 0) o += t(sx - 30, 150, 'p(s′,r|s,a)', 'sm'); });
      });
      if (maxed) o += p('M' + (x0 - 70) + ' 104 Q' + x0 + ' 84 ' + (x0 + 70) + ' 104', 'ac') + t(x0 + 8, 84, 'max', 'h acc');
      return o;
    }
    s += tree(165, 'Bellman expectation', 'value of following π', false) + t(165, 214, 'V^π(s) = Σ π(a|s) Σ p(s′,r|s,a) [r + γ V^π(s′)]', 'sm mid');
    s += tree(495, 'Bellman optimality', 'value of acting best', true) + t(495, 214, 'V*(s) = max_a Σ p(s′,r|s,a) [r + γ V*(s′)]', 'sm mid');
    s += t(330, 240, 'read bottom-up: values of next states flow back (“are backed up”) into the value of s', 'sm mid acc');
    el.innerHTML = svg(W, H, s, 'Backup diagrams for the two Bellman equations');
    note(el, 'Open circles are states, filled dots are actions. The left tree <b>averages</b> over the actions the policy would take; the right tree takes the <b>max</b>. Both then average over where the world might send you, and add the discounted value of landing there.');
  };
  F.gpi = function (el) {
    var W = 560, H = 230, s = '';
    s += p('M60 60 L500 60', 'ln2') + t(510, 64, 'V = V^π', 'h') + p('M60 190 L500 190', 'ln2') + t(510, 194, 'π = greedy(V)', 'h');
    var pts = [[70, 190], [120, 60], [170, 190], [230, 60], [270, 190], [330, 60], [360, 190], [410, 60], [430, 190], [462, 70], [470, 180]];
    for (var i = 0; i < pts.length - 1; i++) s += arrow(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], i % 2 ? 'ac' : 'ln');
    s += circ(476, 125, 9, 'k3') + t(476, 150, 'π*, V*', 'h mid');
    s += t(110, 110, 'evaluate', 'sm t1') + t(150, 145, 'improve', 'sm acc');
    s += t(60, 220, 'start: any π, any V', 'sm');
    el.innerHTML = svg(W, H, s, 'Generalized policy iteration');
    note(el, '<b>Generalized policy iteration.</b> Evaluate the policy (move V towards V^π), then improve it (act greedily with respect to V). Each step undoes a little of the other’s work, yet the two meet at the optimum. Almost every RL algorithm in this guide is a version of this zig-zag.');
  };

  // the unified view: depth × width of backups (Sutton & Barto, Fig. 8.11)
  F.unified = function (el) {
    var W = 620, H = 300, s = '';
    s += arrow(80, 270, 590, 270) + t(335, 292, 'width of the backup: one sample → every possibility (needs a model)', 'sm mid');
    s += arrow(60, 260, 60, 20) + '<text x="0" y="0" class="sm" transform="translate(44 210) rotate(-90)">depth: one step → whole episode</text>';
    function cell(x, y, name, sub, key, k) { return '<g class="hot" data-k="' + key + '">' + r(x, y, 230, 104, k, 10) + t(x + 115, y + 24, name, 'h mid') + t(x + 115, y + 40, sub, 'sm mid') + '</g>'; }
    s += cell(90, 150, 'Temporal-difference', 'one sampled step, then V(s′)', 'td', 'k1') + p('M205 210 V230', 'ln') + circ(205, 206, 5, 'k1') + circ(205, 235, 5, 'k1');
    s += cell(350, 150, 'Dynamic programming', 'every action and outcome, one step', 'dp', 'k3') + p('M425 212 L465 236 M465 212 V236 M505 212 L465 236', 'ln') + circ(465, 206, 5, 'k3');
    s += cell(90, 30, 'Monte Carlo', 'one sampled episode, to the end', 'mc', 'k6') + p('M205 84 V124', 'ln dash') + circ(205, 80, 5, 'k6') + circ(205, 128, 5, 'k6');
    s += cell(350, 30, 'Exhaustive search', 'every branch, to the end', 'ex', 'k5') + p('M465 82 L425 128 M465 82 L465 128 M465 82 L505 128', 'ln dash');
    el.innerHTML = svg(W, H, s, 'Four ways to back up value');
    hot(el, {
      td: '<b>TD learning</b> (Q-learning, SARSA, the critic in actor-critic): one real step, then trust your own estimate of the next state. Cheap, low variance, a little biased.' + link('05_mc_and_td'),
      dp: '<b>Dynamic programming</b> (value and policy iteration): look at every action and every outcome one step ahead — so you need the model p(s′, r | s, a).' + link('03_dynamic_programming'),
      mc: '<b>Monte Carlo</b> (REINFORCE, and every LLM method that scores a whole answer): run to the end, use the actual return. Unbiased, high variance, must wait for the episode to finish.' + link('05_mc_and_td'),
      ex: '<b>Exhaustive search</b> — every branch to the end. Only possible for tiny problems; tree search (AlphaGo’s MCTS) samples a clever slice of it.'
    }, 'Every method in this guide sits somewhere on this square. Click a corner.');
  };

  // ============================================================== Step 6: the ten-armed testbed
  F.bandit = function (el) {
    var rnd = C.rng(2026), q = [], i, W = 640, H = 260, s = '';
    for (i = 0; i < 10; i++) q.push(C.gauss(rnd));
    var best = C.argmax(q), P = plot(50, 16, 570, 200, [0, 10], [-3.2, 3.2]);
    s += P.axes + p('M50 ' + P.y(0) + ' H620', 'ln2 dash') + t(44, P.y(0) + 4, '0', 'sm end') + t(44, P.y(2) + 4, '2', 'sm end') + t(44, P.y(-2) + 4, '−2', 'sm end');
    for (i = 0; i < 10; i++) {
      var cx = P.x(i + 0.5), d = '';
      for (var k = -30; k <= 30; k++) { var z = k / 10, w = 22 * Math.exp(-z * z / 2); d += (k === -30 ? 'M' : 'L') + (cx + w).toFixed(1) + ' ' + P.y(q[i] + z).toFixed(1); }
      for (k = 30; k >= -30; k--) { var z2 = k / 10, w2 = 22 * Math.exp(-z2 * z2 / 2); d += 'L' + (cx - w2).toFixed(1) + ' ' + P.y(q[i] + z2).toFixed(1); }
      s += '<path d="' + d + 'Z" class="' + (i === best ? 'k3' : 'k1') + '" style="fill-opacity:.55"/>' + p('M' + (cx - 16) + ' ' + P.y(q[i]) + ' H' + (cx + 16), i === best ? 'ac' : 'ln') + t(cx, 236, 'arm ' + (i + 1), 'sm mid');
    }
    s += t(P.x(best + 0.5), P.y(q[best]) - 26, 'best: q* = ' + q[best].toFixed(2), 'sm mid acc');
    el.innerHTML = svg(W, H, s, 'Ten slot machines with different average payouts');
    note(el, 'Ten arms. Each pull pays a random amount drawn from that arm’s bell curve; the line is its true average q*(a). The agent cannot see these curves — it only sees the payouts of the arms it actually pulls. To find arm ' + (best + 1) + ' it must <b>explore</b>; to profit from it, it must <b>exploit</b>.');
  };

  // ============================================================== Step 7: driving home — MC versus TD (Sutton & Barto, Example 6.1)
  F.mctd = function (el) {
    var D = [['leave office', 0, 30], ['reach car, raining', 5, 40], ['exit highway', 20, 35], ['behind a truck', 30, 40], ['home street', 40, 43], ['arrive home', 43, 43]];
    var mode = 'mc';
    function draw() {
      var W = 660, H = 270, s = '', P = plot(60, 20, 560, 180, [-0.3, 5.3], [25, 46]);
      s += P.axes;
      [25, 30, 35, 40, 45].forEach(function (v) { s += t(54, P.y(v) + 4, String(v), 'sm end') + p('M60 ' + P.y(v) + ' H620', 'ln2'); });
      s += '<text class="sm" transform="translate(18 170) rotate(-90)">predicted total minutes</text>';
      s += '<path class="curve2" d="' + poly(D.map(function (d, i) { return [P.x(i), P.y(d[2])]; })) + '"/>';
      D.forEach(function (d, i) {
        s += circ(P.x(i), P.y(d[2]), 5, 'k1') + t(P.x(i), 222 + (i % 2) * 12, d[0], 'sm mid');
        if (i < D.length - 1) {
          var target = mode === 'mc' ? 43 : D[i + 1][2];
          if (Math.abs(target - d[2]) > 0.1) s += arrow(P.x(i), P.y(d[2]) + (target > d[2] ? -7 : 7), P.x(i), P.y(target), 'ac');
        }
      });
      if (mode === 'mc') s += p('M60 ' + P.y(43) + ' H620', 'ac dash') + t(616, P.y(43) - 6, 'actual outcome: 43', 'sm end acc');
      el.querySelector('.mbox').innerHTML = svg(W, H, s, 'Monte Carlo versus TD updates on the drive home');
      note(el, mode === 'mc' ? '<b>Monte Carlo</b> waits until you are home. Then every prediction is pulled towards what actually happened — 43 minutes. Nothing is learned during the drive.' :
        '<b>TD</b> updates every prediction towards the <i>next</i> prediction, as soon as it is made. When you hit rain at the car, “leave office” is corrected at once from 30 towards 40 — you learn mid-drive, from a guess (that is <b>bootstrapping</b>).');
      el.querySelectorAll('[data-m]').forEach(function (b) { b.classList.toggle('on', b.getAttribute('data-m') === mode); });
    }
    el.innerHTML = '<div class="mbox"></div>';
    ctl(el, '<button class="lb" data-m="mc">Monte Carlo</button><button class="lb" data-m="td">TD(0)</button><span>arrows = the direction each prediction is updated</span>').addEventListener('click', function (e) { var m = e.target.getAttribute('data-m'); if (m) { mode = m; draw(); } });
    draw();
  };

  // ============================================================== Step 8: a Q-table filling in, one update at a time
  F.qtable = function (el) {
    var N = 6, Q, s, rnd, steps, ep, msg, alpha = 0.5, gamma = 0.9;
    function reset() { Q = []; for (var i = 0; i < N; i++) Q.push([0, 0]); s = 0; rnd = C.rng(4); steps = 0; ep = 0; msg = 'An empty table: every score is 0. The agent starts in the left square; the ★ on the right pays +1.'; }
    function stepOnce() {
      var a = rnd() < 0.3 || Q[s][0] === Q[s][1] ? (rnd() < 0.5 ? 0 : 1) : C.argmax(Q[s]);
      var s2 = Math.max(0, s + (a ? 1 : -1)), done = s2 === N - 1, rw = done ? 1 : 0;
      var nextMax = done ? 0 : Math.max(Q[s2][0], Q[s2][1]), target = rw + gamma * nextMax, td = target - Q[s][a], old = Q[s][a];
      Q[s][a] += alpha * td; steps++;
      msg = 'In square ' + s + ' it went <b>' + (a ? 'right' : 'left') + '</b>, landed in ' + (done ? 'the ★' : 'square ' + s2) + ', reward ' + rw + '. Target = ' + rw + ' + 0.9 × ' + nextMax.toFixed(3) + ' = <b>' + target.toFixed(3) + '</b>. Q(' + s + ', ' + (a ? 'right' : 'left') + ') moves halfway: ' + old.toFixed(3) + ' → <b>' + Q[s][a].toFixed(3) + '</b>.';
      var hl = [s, a];
      if (done) { ep++; s = 0; msg += ' Episode ' + ep + ' done; back to the start.'; } else s = s2;
      return hl;
    }
    function draw(hl) {
      var W = 620, H = 210, x0 = 40, cw = 90, out = '';
      for (var i = 0; i < N; i++) {
        out += r(x0 + i * cw, 10, cw - 6, 44, i === N - 1 ? 'k3' : 'bx', 6) + t(x0 + i * cw + (cw - 6) / 2, 37, i === N - 1 ? '★' : 'square ' + i, i === N - 1 ? 'lg mid' : 'sm mid');
        if (i === s) out += circ(x0 + i * cw + (cw - 6) / 2, 32, 9, 'agent');
        if (i < N - 1) [0, 1].forEach(function (a) {
          var v = Q[i][a], y = 76 + a * 52, on = hl && hl[0] === i && hl[1] === a;
          out += r(x0 + i * cw, y, cw - 6, 44, on ? 'acb' : 'bx', 6) + (v ? heat(v) + ' x="' + (x0 + i * cw + 3) + '" y="' + (y + 3) + '" width="' + (cw - 12) + '" height="38" rx="4"/>' : '') + t(x0 + i * cw + (cw - 6) / 2, y + 27, v.toFixed(3), 'h mid');
        });
      }
      out += t(34, 102, '← left', 'sm end') + t(34, 154, 'right →', 'sm end') + t(x0, 198, 'α = 0.5, γ = 0.9, 30% random moves · steps: ' + steps + ' · episodes: ' + ep, 'sm');
      el.querySelector('.qbox').innerHTML = svg(W, H, out, 'A Q-table for a six-square corridor');
      note(el, msg);
    }
    el.innerHTML = '<div class="qbox"></div>';
    reset();
    ctl(el, '<button class="lb" data-a="1">one update</button><button class="lb" data-a="20">20 updates</button><button class="lb" data-a="r">reset</button>').addEventListener('click', function (e) {
      var a = e.target.getAttribute('data-a'); if (!a) return;
      if (a === 'r') { reset(); draw(); return; }
      var hl; for (var k = 0; k < +a; k++) hl = stepOnce(); draw(hl);
    });
    draw();
  };

  // ============================================================== Ch 6: cliff walking
  F.cliff = function (el) {
    var sa = C.cliffRun('sarsa', { runs: 20 }, 4), q = C.cliffRun('q', { runs: 20 }, 4), W = 12, H = 4, cs = 44, s = '';
    for (var i = 0; i < W * H; i++) {
      var x = (i % W) * cs + 10, y = Math.floor(i / W) * cs + 10, cliff = i > 36 && i < 47;
      s += '<rect x="' + (x + 1) + '" y="' + (y + 1) + '" width="' + (cs - 2) + '" height="' + (cs - 2) + '" rx="4" class="cell' + (cliff ? ' pit' : i === 47 ? ' goal' : '') + '"/>';
    }
    s += t(10 + 6.5 * cs, 10 + 3.5 * cs + 4, 'the cliff: −100 and back to start', 'sm mid');
    s += t(10 + cs / 2, 10 + 3.5 * cs + 4, 'S', 'h mid') + t(10 + 11.5 * cs, 10 + 3.5 * cs + 5, '★', 'lg mid');
    function path(P, c, off) { return '<path class="' + c + '" style="stroke-width:3;fill:none" d="' + poly(P.map(function (st) { return [(st % W) * cs + 10 + cs / 2 + off, Math.floor(st / W) * cs + 10 + cs / 2 + off]; })) + '"/>'; }
    s += path(sa.path, 'curve3', -3) + path(q.path, 'curve', 3);
    s += t(10, 205, 'SARSA (on-policy): safe path, ' + (sa.path.length - 1) + ' moves · average online return ' + C.mean(sa.sums.slice(-100)).toFixed(0), 'sm t3');
    s += t(10, 220, 'Q-learning (off-policy): optimal edge path, ' + (q.path.length - 1) + ' moves · average online return ' + C.mean(q.sums.slice(-100)).toFixed(0), 'sm acc');
    el.innerHTML = svg(W * cs + 20, 230, s, 'Cliff walking: SARSA versus Q-learning');
    note(el, 'Both explore with ε = 0.1. <b>Q-learning</b> learns the value of the <i>best</i> policy, so its path hugs the cliff — but while it is still exploring, a random step sometimes throws it off, and its online return is worse. <b>SARSA</b> learns the value of the policy it is <i>actually running</i>, random steps included, so it keeps a safe distance. Returns are −1 per step, −100 per fall, averaged over the last 100 of 500 episodes.');
  };

  // ============================================================== Step 9: a table versus a function
  F.fa = function (el) {
    var W = 660, H = 230, s = '', i;
    s += t(160, 18, 'a table: one number per state', 'h mid') + t(500, 18, 'a function: shared parameters', 'h mid');
    var P1 = plot(20, 34, 280, 150, [0, 12], [0, 1]), P2 = plot(360, 34, 280, 150, [0, 12], [0, 1]);
    s += P1.axes + P2.axes;
    var tru = function (x) { return 0.15 + 0.7 / (1 + Math.exp(-(x - 6) / 1.6)); };
    for (i = 0; i < 12; i++) { var v = tru(i + 0.5) * (i === 7 ? 1 : 0.85 + 0.15 * Math.sin(i)); s += r(P1.x(i) + 2, P1.y(i === 7 ? v + 0.12 : v), 19, P1.y(0) - P1.y(i === 7 ? v + 0.12 : v), i === 7 ? 'acb' : 'k1', 2); }
    s += arrow(P1.x(7.5), P1.y(0.98), P1.x(7.5), P1.y(0.86), 'ac') + t(P1.x(7.5), 30 + 14, 'update s = 7', 'sm mid acc');
    s += t(160, 202, 'only state 7 changes — its neighbours learn nothing', 'sm mid');
    var pts1 = [], pts2 = [];
    for (i = 0; i <= 60; i++) { var x = i / 5; pts1.push([P2.x(x), P2.y(tru(x) * 0.92)]); pts2.push([P2.x(x), P2.y(tru(x) * 0.92 + 0.1 * Math.exp(-Math.pow(x - 7.5, 2) / 6))]); }
    s += '<path class="curve2" style="opacity:.45" d="' + poly(pts1) + '"/><path class="curve" d="' + poly(pts2) + '"/>';
    s += arrow(P2.x(7.5), P2.y(0.98), P2.x(7.5), P2.y(0.9), 'ac') + t(P2.x(7.5), 44, 'update s = 7', 'sm mid acc');
    s += t(500, 202, 'nearby states move too: generalisation (good)', 'sm mid') + t(500, 216, '— and the target you aimed at moves (dangerous)', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Tabular values versus function approximation');
    note(el, 'A real problem — an Atari screen, a robot’s joint angles, a sentence — has far too many states for a table. So we fit <b>V(s; w)</b> or <b>Q(s, a; w)</b> with a network. One gradient step changes w, and w is shared by every state.');
  };

  F.triad = function (el) {
    var W = 600, H = 300, s = '';
    s += '<circle cx="230" cy="120" r="92" class="k1" style="fill-opacity:.35"/><circle cx="370" cy="120" r="92" class="k6" style="fill-opacity:.35"/><circle cx="300" cy="215" r="92" class="k3" style="fill-opacity:.35"/>';
    s += t(190, 92, 'function', 'h mid') + t(190, 107, 'approximation', 'h mid') + t(410, 92, 'bootstrapping', 'h mid') + t(410, 107, '(TD targets)', 'sm mid') + t(300, 270, 'off-policy data', 'h mid') + t(300, 285, '(replay, Q-learning)', 'sm mid');
    s += '<g class="hot" data-k="mid">' + circ(300, 152, 26, 'acb') + t(300, 150, 'deadly', 'h mid acc') + t(300, 163, 'triad', 'h mid acc') + '</g>';
    s += '<g class="hot" data-k="tab">' + t(300, 70, 'tabular Q-learning', 'sm mid') + t(300, 82, '(safe)', 'sm mid') + '</g>';
    s += '<g class="hot" data-k="mc">' + t(140, 190, 'MC + network', 'sm mid') + t(140, 202, '(safe)', 'sm mid') + '</g>';
    s += '<g class="hot" data-k="dqn">' + t(520, 200, 'DQN lives in', 'sm mid') + t(520, 212, 'the middle —', 'sm mid') + t(520, 224, 'tamed by target', 'sm mid') + t(520, 236, 'net + replay', 'sm mid') + '</g>';
    el.innerHTML = svg(W, H, s, 'The deadly triad');
    hot(el, {
      mid: '<b>All three together can diverge</b>: values grow without bound even on simple problems (Baird’s counterexample). Each ingredient is useful; the combination removes the guarantees.',
      tab: '<b>Tabular Q-learning</b> bootstraps and is off-policy but has no function approximation: it provably converges.',
      mc: '<b>Monte Carlo with a network</b> uses function approximation but no bootstrapping: it is just supervised regression onto returns.',
      dqn: '<b>DQN</b> uses all three. Its two famous tricks — a frozen <b>target network</b> and a <b>replay buffer</b> — make the combination stable enough in practice.' + link('07_dqn')
    }, 'Click a label. The danger is the overlap, not any one circle.');
  };

  // ============================================================== Step 10: the Nature DQN CNN
  F.naturecnn = function (el) {
    var L = [
      ['in', 'input', '4 × 84 × 84', '4 grey frames', 0, 'k1'],
      ['c1', 'conv 8×8, stride 4', '32 × 20 × 20', '+ ReLU', 4 * 8 * 8 * 32 + 32, 'k6'],
      ['c2', 'conv 4×4, stride 2', '64 × 9 × 9', '+ ReLU', 32 * 4 * 4 * 64 + 64, 'k6'],
      ['c3', 'conv 3×3, stride 1', '64 × 7 × 7', '+ ReLU', 64 * 3 * 3 * 64 + 64, 'k6'],
      ['fc', 'fully connected', '512', '3136 → 512', 3136 * 512 + 512, 'k2'],
      ['out', 'Q-values', '18', 'one per action', 512 * 18 + 18, 'k3']];
    var tot = L.reduce(function (a, l) { return a + l[4]; }, 0), W = 680, H = 230, s = '';
    L.forEach(function (l, i) {
      var x = 10 + i * 112, h = [120, 100, 82, 70, 120, 60][i], y = 100 - h / 2;
      s += '<g class="hot" data-k="' + l[0] + '">' + r(x, y, 92, h, l[5], 6) + t(x + 46, y + h / 2 - 4, l[2], 'h mid') + t(x + 46, y + h / 2 + 10, l[3], 'sm mid') + '</g>';
      s += t(x + 46, 180, l[1], 'sm mid') + (l[4] ? t(x + 46, 194, l[4].toLocaleString('en-US') + ' params', 'sm mid') : '');
      if (i < L.length - 1) s += arrow(x + 93, 100, x + 109, 100);
    });
    s += t(10, 220, 'total ' + tot.toLocaleString('en-US') + ' parameters — ' + Math.round(100 * L[4][4] / tot) + '% of them in the one fully connected layer', 'sm acc');
    el.innerHTML = svg(W, H, s, 'The Nature DQN convolutional network');
    hot(el, {
      in: '<b>Input: 4 stacked frames</b>, each converted to grey and resized to 84 × 84. One frame cannot show which way the ball is moving; four can. Stacking frames is how DQN makes the observation (nearly) Markov.',
      c1: '<b>Conv 1:</b> 32 filters of 8 × 8 with stride 4. (84 − 8)/4 + 1 = 20. Big stride, early downsampling — like the stem of a ResNet. ' + (L[1][4]).toLocaleString('en-US') + ' parameters.',
      c2: '<b>Conv 2:</b> 64 filters of 4 × 4, stride 2: (20 − 4)/2 + 1 = 9.',
      c3: '<b>Conv 3:</b> 64 filters of 3 × 3, stride 1: 9 − 3 + 1 = 7. No pooling anywhere — pooling throws away <i>where</i> things are, and for control position is everything.',
      fc: '<b>Fully connected, 512 units</b> on the flattened 64 × 7 × 7 = 3136 features. This single layer holds most of the parameters.',
      out: '<b>One output per action</b> (18 for the full Atari joystick): the network predicts Q(s, a) for every action in one forward pass, so picking the greedy action is one argmax.'
    }, 'The network from Mnih et al. (2015). Click a layer. For scale: a ResNet-18 has about 11.7 million parameters; this has ' + (tot / 1e6).toFixed(2) + ' million.');
  };

  F.dqnloop = function (el) {
    var W = 680, H = 250, s = '';
    s += box(20, 30, 130, 60, 'Atari emulator', 'the environment', 'k3', 'env');
    s += box(220, 30, 170, 60, 'Replay buffer', 'last 1M transitions', 'k2', 'buf');
    s += box(470, 30, 190, 60, 'Online Q-network', 'θ · trained every 4 steps', 'k6', 'onl');
    s += box(470, 160, 190, 60, 'Target network', 'θ⁻ · frozen copy', 'k1', 'tgt');
    s += box(220, 160, 170, 60, 'TD loss', '(y − Q(s,a;θ))²', 'acb', 'loss');
    s += arrow(150, 52, 218, 52) + t(184, 46, '(s,a,r,s′)', 'sm mid');
    s += arrow(390, 60, 468, 60) + t(430, 52, 'minibatch 32', 'sm mid');
    s += arrow(565, 90, 565, 158, 'ac dash') + t(572, 128, 'copy θ → θ⁻', 'sm acc') + t(572, 142, 'every 10k steps', 'sm');
    s += arrow(468, 190, 392, 190) + t(430, 182, 'y = r + γ max Q(s′;θ⁻)', 'sm mid');
    s += arrow(520, 90, 380, 162) + t(462, 132, 'Q(s,a;θ)', 'sm');
    s += p('M220 190 H100 V92', 'ln dash') + t(108, 178, 'gradient on θ only', 'sm');
    s += curveArrow(470, 74, 150, 74, -40, 'ln') + t(330, 16, 'ε-greedy action from the online net', 'sm mid');
    el.innerHTML = svg(W, H, s, 'The DQN training loop');
    hot(el, {
      env: '<b>The emulator</b> runs the game. DQN repeats each action for 4 frames (frame-skip) and sees the stacked, resized screens.',
      buf: '<b>The replay buffer</b> stores the last million transitions. Sampling random minibatches from it breaks the strong correlation between consecutive frames — so the data looks more like the i.i.d. batches SGD expects — and lets every transition be reused many times.',
      onl: '<b>The online network</b> is the one being trained and the one that chooses actions (ε-greedy, with ε annealed from 1.0 to 0.1).',
      tgt: '<b>The target network</b> is a copy of the online network, frozen for 10,000 steps. It computes the TD target, so the target stops moving every time θ changes.',
      loss: '<b>The loss</b> is a regression: make Q(s, a; θ) match y. DQN used the Huber loss (by clipping the TD error to [−1, 1]) and RMSProp.'
    }, 'Click a block. Two ideas make it work: <b>replay</b> (decorrelate and reuse data) and a <b>target network</b> (stop chasing your own tail).');
  };

  // ============================================================== Step 11: policy gradient intuition
  F.pg = function (el) {
    var W = 660, H = 240, s = '', before = [0.3, 0.4, 0.3], G = [2, 9, 5], b = C.mean(G), lr = 0.12;
    var th = before.map(Math.log), A = G.map(function (g) { return g - b; });
    th = th.map(function (v, i) { return v + lr * A[i]; });
    var after = C.softmax(th), names = ['left', 'stay', 'right'];
    s += t(110, 18, 'policy before', 'h mid') + t(330, 18, 'return of each try', 'h mid') + t(550, 18, 'policy after', 'h mid');
    names.forEach(function (n, i) {
      var y = 40 + i * 62;
      s += r(20, y, 180 * before[i], 34, 'k1', 4) + t(24 + 180 * before[i], y + 22, (before[i] * 100).toFixed(0) + '%', 'sm') + t(20, y + 48, n, 'sm');
      s += r(260, y, 16 * G[i], 34, 'bx', 4) + t(266 + 16 * G[i], y + 22, 'G = ' + G[i], 'sm') + t(260, y + 48, 'advantage G − b = ' + fx(A[i], 1), 'sm ' + (A[i] > 0 ? 't3' : 't5'));
      s += r(470, y, 180 * after[i], 34, A[i] > 0 ? 'k3' : 'k5', 4) + t(474 + 180 * after[i], y + 22, (after[i] * 100).toFixed(0) + '%', 'sm');
    });
    s += p('M' + (260 + 16 * b) + ' 34 V222', 'ac dash') + t(264 + 16 * b, 232, 'baseline b = mean = ' + b.toFixed(1), 'sm acc');
    el.innerHTML = svg(W, H, s, 'A policy-gradient step');
    note(el, 'The policy tried each action once and saw the return that followed. The update: <b>push up the log-probability of each action in proportion to how much better than average it did</b>. “Stay” beat the baseline, so it gains probability; “left” did worse, so it loses. No action is ever told it was <i>right</i> — they are only graded.');
  };

  // ============================================================== Step 12: actor-critic network
  F.ac = function (el) {
    var W = 660, H = 250, s = '';
    s += box(10, 95, 110, 60, 'observation', 'pixels or state', 'k1', 'obs');
    s += box(160, 85, 140, 80, 'shared encoder', 'CNN or MLP', 'k6', 'enc');
    s += box(350, 30, 140, 60, 'actor head', 'π(a | s)', 'k3', 'actor');
    s += box(350, 160, 140, 60, 'critic head', 'V(s)', 'k2', 'critic');
    s += box(530, 95, 120, 60, 'advantage', 'Â = r + γV(s′) − V(s)', 'acb', 'adv');
    s += arrow(120, 125, 158, 125) + arrow(300, 110, 348, 64) + arrow(300, 140, 348, 186);
    s += arrow(490, 190, 560, 157) + arrow(560, 93, 492, 62, 'ac') + t(540, 60, 'scales the', 'sm') + t(540, 72, 'actor’s update', 'sm');
    s += t(420, 238, 'critic trained by regression onto returns / TD targets', 'sm mid');
    el.innerHTML = svg(W, H, s, 'An actor-critic network');
    hot(el, {
      obs: '<b>Observation.</b> For Atari or a robot camera it is an image; for a simulated robot it is a vector of joint angles and velocities.',
      enc: '<b>Shared encoder.</b> One trunk, two heads — the same pattern as a detector with classification and box heads. Some implementations use two separate networks instead.',
      actor: '<b>The actor</b> outputs the policy: a softmax over discrete actions, or the mean and spread of a Gaussian for continuous ones.',
      critic: '<b>The critic</b> outputs one number, the value of the current state. It is a learned baseline.',
      adv: '<b>The advantage</b> — how much better the action turned out than the critic expected. Positive: make that action more likely. Negative: less likely. Using the critic’s estimate instead of the full return cuts the variance of the policy gradient.'
    }, 'Click a block. The actor decides; the critic judges; their difference — the advantage — is the learning signal.');
  };

  F.gaelambda = function (el) {
    var W = 660, H = 250, s = '', rows = [[0, 'k1', 'λ = 0: one-step TD (low variance, biased)'], [0.9, 'k6', 'λ = 0.9'], [0.95, 'k2', 'λ = 0.95: the usual PPO default'], [1, 'k5', 'λ = 1: Monte Carlo (unbiased, high variance)']];
    rows.forEach(function (row, j) {
      var y0 = 14 + j * 58;
      s += t(10, y0 + 12, row[2], 'sm');
      for (var k = 0; k < 30; k++) { var w = Math.pow(0.99 * row[0], k), h = (k === 0 ? 1 : w) * 34; s += r(10 + k * 21, y0 + 52 - h, 17, h, row[1], 1.5); }
    });
    s += t(10, 246, 'weight on the TD error δ that is k steps ahead: (γλ)ᵏ, with γ = 0.99', 'sm');
    el.innerHTML = svg(W, H, s, 'How GAE weights future TD errors');
    note(el, '<b>GAE</b> builds the advantage from TD errors δₜ = rₜ + γV(sₜ₊₁) − V(sₜ): Âₜ = δₜ + (γλ)δₜ₊₁ + (γλ)²δₜ₊₂ + … One knob, λ, slides between trusting the critic (λ = 0) and trusting the actual rewards (λ = 1).');
  };

  // ============================================================== Step 13: the PPO clip
  F.ppoclip = function (el) {
    var W = 660, H = 250, s = '', eps = 0.2;
    [[1, 'A > 0: the action was better than expected', 20], [-1, 'A < 0: the action was worse than expected', 350]].forEach(function (pp) {
      var A = pp[0], x0 = pp[2] + 30, P = plot(x0, 40, 250, 160, [0, 2], [-2, 2]);
      s += t(pp[2] + 155, 18, pp[1], 'h mid') + P.axes + p('M' + x0 + ' ' + P.y(0) + ' H' + (x0 + 250), 'ln2');
      s += r(P.x(1 - eps), 40, P.x(1 + eps) - P.x(1 - eps), 160, 'bk', 0);
      var pts = [], unc = [];
      for (var i = 0; i <= 100; i++) { var ra = i / 50; pts.push([P.x(ra), P.y(C.ppoClip(ra, A, eps).obj)]); unc.push([P.x(ra), P.y(ra * A)]); }
      s += '<path class="curve2 dash" style="opacity:.6" d="' + poly(unc) + '"/><path class="curve" style="stroke-width:3" d="' + poly(pts) + '"/>';
      s += t(P.x(1), 214, '1', 'sm mid') + t(P.x(1 - eps), 214, '1−ε', 'sm mid') + t(P.x(1 + eps), 214, '1+ε', 'sm mid') + t(x0 + 250, 230, 'ratio r = π_new / π_old', 'sm end');
      if (A > 0) s += t(P.x(1.6), P.y(1.2) + 20, 'flat: no reward', 'sm mid acc') + t(P.x(1.6), P.y(1.2) + 33, 'for going further', 'sm mid acc');
      else s += t(P.x(0.4), P.y(-0.8) + 20, 'flat: already', 'sm mid acc') + t(P.x(0.4), P.y(-0.8) + 33, 'pushed down enough', 'sm mid acc');
    });
    el.innerHTML = svg(W, H, s, 'The PPO clipped objective');
    note(el, 'The thick line is PPO’s objective for one sample; the dashed line is the plain importance-weighted objective r·A. Inside the shaded band (ε = 0.2) they agree. Outside it, in the direction the update wants to go, the objective goes flat — the gradient is zero — so one batch of data cannot drag the policy too far from the one that collected it.');
  };

  F.ppoloop = function (el) {
    var W = 660, H = 220, s = '';
    s += box(20, 70, 140, 70, '1 · collect', '8 envs × 128 steps', 'k3', 'col');
    s += box(190, 70, 140, 70, '2 · advantages', 'GAE (γ 0.99, λ 0.95)', 'k2', 'adv');
    s += box(360, 70, 140, 70, '3 · optimise', '4 epochs × 4 minibatches', 'k6', 'opt');
    s += box(530, 70, 110, 70, '4 · repeat', 'π_old ← π', 'k1', 'rep');
    s += arrow(160, 105, 188, 105) + arrow(330, 105, 358, 105) + arrow(500, 105, 528, 105);
    s += curveArrow(585, 142, 90, 142, -60, 'ac dash') + t(330, 210, 'the data is thrown away after each round: PPO is on-policy', 'sm mid acc');
    s += t(430, 58, 'clipped loss + value loss − entropy bonus', 'sm mid');
    el.innerHTML = svg(W, H, s, 'One PPO iteration');
    hot(el, {
      col: '<b>Collect.</b> Run the current policy in N parallel environments for T steps: N × T = 1,024 transitions here (the CleanRL Atari default). Store observations, actions, log-probabilities, rewards, values.',
      adv: '<b>Advantages.</b> Compute GAE advantages and value targets for every step, bootstrapping from V at the end of the rollout. Normalise advantages within each minibatch.',
      opt: '<b>Optimise.</b> Several passes (epochs) of minibatch SGD over the same data. The clip is what makes re-using it safe. Track approximate KL and the fraction of samples clipped.',
      rep: '<b>Repeat.</b> The updated policy becomes π_old and collects fresh data. Old data is discarded.'
    }, 'Click a stage. These numbers are the common Atari defaults; MuJoCo runs typically use 1 env × 2048 steps and 10 epochs.');
  };

  // ============================================================== Step 14: a Gaussian policy for continuous actions
  F.gauss = function (el) {
    var W = 660, H = 230, s = '', P = plot(40, 20, 580, 160, [-1.6, 1.6], [0, 2.2]);
    s += P.axes;
    function g(mu, sd, cls, tanh) {
      var pts = [];
      for (var i = 0; i <= 200; i++) {
        var a = -1.58 + i * 3.16 / 200, dens;
        if (tanh) { if (Math.abs(a) >= 0.999) continue; var u = 0.5 * Math.log((1 + a) / (1 - a)); dens = Math.exp(-Math.pow(u - mu, 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI)) / (1 - a * a); }
        else dens = Math.exp(-Math.pow(a - mu, 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI));
        pts.push([P.x(a), P.y(Math.min(2.2, dens))]);
      }
      return '<path class="' + cls + '" d="' + poly(pts) + '"/>';
    }
    s += g(0.3, 0.25, 'curve', false) + g(0.3, 0.7, 'curve3', true) + p('M' + P.x(0.55) + ' 20 V180', 'curve2') + circ(P.x(0.55), 20, 4, 'f1');
    s += p('M' + P.x(-1) + ' 20 V180 M' + P.x(1) + ' 20 V180', 'ln2 dash') + t(P.x(-1), 196, '−1 (limit)', 'sm mid') + t(P.x(1), 196, '+1 (limit)', 'sm mid') + t(P.x(0), 196, 'torque', 'sm mid');
    s += t(P.x(0.3), 30, 'PPO: Gaussian, mean μ(s), std σ', 'sm acc') + t(P.x(-1.5), 120, 'SAC: tanh-squashed,', 'sm t3') + t(P.x(-1.5), 134, 'kept wide by entropy', 'sm t3') + t(P.x(0.62), 60, 'DDPG/TD3: one number', 'sm t1');
    el.innerHTML = svg(W, H, s, 'Policies over a continuous action');
    note(el, 'For a joint torque you cannot list every action, so the policy outputs the <b>parameters of a distribution</b>. The actor network predicts μ(s) (and often log σ); the action is sampled from N(μ, σ²). SAC squashes the sample through tanh to respect the limits; DDPG and TD3 output a single deterministic action and add noise only to explore.');
  };

  // ============================================================== Step 15: sim-to-real
  F.sim2real = function (el) {
    var W = 680, H = 250, s = '';
    s += box(10, 80, 150, 80, 'GPU simulator', '4,096 robots in parallel', 'k3', 'sim');
    s += box(190, 80, 150, 80, 'randomise', 'mass, friction, delay, terrain', 'k2', 'dr');
    s += box(370, 80, 130, 80, 'train policy', 'PPO · billions of steps', 'k6', 'train');
    s += box(530, 80, 140, 80, 'real robot', 'zero-shot transfer', 'k1', 'real');
    s += arrow(160, 120, 188, 120) + arrow(340, 120, 368, 120) + arrow(500, 120, 528, 120, 'ac');
    for (var i = 0; i < 26; i++) { var a = i * 2.4, rr = 18 + (i % 5) * 7; s += circ(265 + Math.cos(a) * rr * 1.5, 200 + Math.sin(a) * rr * 0.5, 3, 'f2'); }
    s += t(265, 246, 'each dot: one randomised world', 'sm mid') + circ(600, 200, 7, 'acf') + t(600, 228, 'reality: just one more variation', 'sm mid acc');
    s += t(340, 30, 'the reality gap: the simulator is wrong in ways you cannot list in advance', 'h mid') + t(340, 48, 'so train over many wrong simulators and hope reality is in the crowd', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Sim-to-real with domain randomisation');
    hot(el, {
      sim: '<b>Massively parallel simulation</b> (Isaac Gym/Lab, MuJoCo MJX, Brax) runs thousands of robots on one GPU, so minutes of wall-clock time give years of experience. Rudin et al. (2022) trained quadruped walking in about 20 minutes this way.',
      dr: '<b>Domain randomisation</b>: every episode draws new physics — masses, friction, motor strength, sensor noise, latency, terrain. The policy cannot overfit to one simulator because there isn’t one.',
      train: '<b>Train</b>, usually with PPO (it parallelises trivially). Often a <b>curriculum</b> raises terrain difficulty as the robot improves.',
      real: '<b>Deploy</b> on hardware with no further training (“zero-shot”). If the randomisation covered reality, it just works; if not, the robot falls and you widen or re-centre the ranges.'
    }, 'Click a block. This is the recipe behind most learned legged locomotion today.');
  };
  F.teacher = function (el) {
    var W = 660, H = 230, s = '';
    s += r(10, 10, 300, 210, 'bk', 10) + t(160, 32, 'phase 1 · in simulation only', 'h mid');
    s += box(30, 50, 120, 56, 'privileged state', 'terrain map, friction', 'k2', 'priv') + box(170, 50, 120, 56, 'teacher policy', 'trained with RL', 'k6', 'teach') + arrow(150, 78, 168, 78);
    s += t(160, 140, 'the teacher sees things no real', 'sm mid') + t(160, 154, 'sensor can measure — learning is easy', 'sm mid');
    s += r(350, 10, 300, 210, 'bk', 10) + t(500, 32, 'phase 2 · distil, then deploy', 'h mid');
    s += box(370, 50, 120, 56, 'what a robot feels', 'joints, IMU, history', 'k1', 'proprio') + box(510, 50, 120, 56, 'student policy', 'imitates teacher', 'k3', 'student') + arrow(490, 78, 508, 78);
    s += arrow(230, 108, 560, 108, 'ac dash') + t(395, 124, 'teacher’s actions become labels', 'sm mid acc');
    s += t(500, 170, 'the student must infer terrain from', 'sm mid') + t(500, 184, 'how its own body has been moving', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Teacher-student training with privileged information');
    hot(el, {
      priv: '<b>Privileged information</b> exists only in the simulator: exact terrain heights, friction coefficients, contact forces.',
      teach: '<b>The teacher</b> learns with RL using that information. Because its inputs are clean and complete, RL converges much faster.',
      proprio: '<b>Proprioception</b> — joint angles, velocities, the inertial sensor — plus a short history of them. This is what the real robot will have.',
      student: '<b>The student</b> is trained by imitation (supervised learning) to output the teacher’s action from realistic inputs. This turns a hard RL problem into an easy supervised one — a trick from Lee et al. (2020) and Kumar et al. (RMA, 2021).'
    }, 'Click a block. RL where it is easy (with perfect information), supervised learning where it must run (with real sensors).');
  };

  // ============================================================== Step 16: where the data comes from
  F.fourways = function (el) {
    var W = 640, H = 290, s = '';
    s += t(240, 18, 'you have a reward signal', 'h mid') + t(500, 18, 'you have no reward, only examples', 'h mid');
    s += '<text class="h" transform="translate(22 110) rotate(-90)">can interact</text><text class="h" transform="translate(22 250) rotate(-90)">fixed dataset</text>';
    function q(x, y, k, key, title, sub, ex) { return '<g class="hot" data-k="' + key + '">' + r(x, y, 250, 120, k, 10) + t(x + 125, y + 30, title, 'lg mid') + t(x + 125, y + 50, sub, 'sm mid') + t(x + 125, y + 96, ex, 'sm mid') + '</g>'; }
    s += q(115, 30, 'k6', 'online', 'online RL', 'trial and error, with reward', 'DQN, PPO, SAC, GRPO');
    s += q(375, 30, 'k3', 'dagger', 'interactive imitation', 'ask an expert in the states you reach', 'DAgger');
    s += q(115, 160, 'k2', 'offline', 'offline RL', 'learn from a logged dataset with rewards', 'CQL, IQL, decision transformer');
    s += q(375, 160, 'k1', 'bc', 'imitation learning', 'copy demonstrations', 'behaviour cloning · inverse RL');
    el.innerHTML = svg(W, H, s, 'Four ways to learn a policy, by where the data comes from');
    hot(el, {
      online: '<b>Online RL</b>: everything in steps 1–14. Most flexible, most expensive: the agent must generate its own data, including mistakes.',
      dagger: '<b>DAgger</b> fixes behaviour cloning’s compounding errors by letting the learner drive and asking the expert to label the states the learner actually visits.',
      offline: '<b>Offline RL</b>: a fixed log of (s, a, r, s′) — from hospitals, recommender systems, old robot runs. The danger is valuing actions the data never tried; conservative methods penalise them.',
      bc: '<b>Behaviour cloning</b> is supervised learning: state in, expert action out. SFT of an LLM is behaviour cloning on human-written answers. <b>Inverse RL</b> instead infers the reward the expert seems to be maximising.'
    }, 'Click a quadrant. A <b>world model</b> can sit inside any of them: learn the dynamics, then plan or imagine with it.');
  };
  F.worldmodel = function (el) {
    var W = 660, H = 230, s = '';
    s += box(10, 80, 110, 60, 'observation', 'image', 'k1', 'obs') + box(150, 80, 110, 60, 'encoder', 'CNN → latent z', 'k6', 'enc');
    s += box(300, 20, 160, 60, 'dynamics model', 'z, a → ẑ′, r̂', 'k2', 'dyn') + box(300, 150, 160, 60, 'decoder', 'z → image (optional)', 'bx', 'dec');
    s += box(500, 80, 150, 60, 'actor-critic', 'trained on dreams', 'k3', 'ac');
    s += arrow(120, 110, 148, 110) + arrow(260, 100, 298, 56) + arrow(260, 120, 298, 176) + arrow(460, 56, 498, 100);
    s += curveArrow(470, 30, 540, 76, -30, 'ac dash') + t(560, 30, 'imagine 15 steps ahead', 'sm acc');
    s += curveArrow(575, 142, 70, 142, -70, 'ln dash') + t(330, 228, 'act in the real world only to collect data for the model', 'sm mid');
    el.innerHTML = svg(W, H, s, 'A latent world model');
    hot(el, {
      obs: '<b>Real observations</b> are expensive. A world model squeezes more out of each one.',
      enc: '<b>The encoder</b> compresses each frame into a small latent state z — the same job as the backbone of a CNN classifier.',
      dyn: '<b>The dynamics model</b> predicts the next latent state and the reward from the current one and an action. It is trained by supervised learning on real transitions.',
      dec: '<b>Reconstructing the image</b> is one way to force the latent to keep useful information. Some methods (MuZero, TD-MPC) skip it and only predict rewards and values.',
      ac: '<b>The policy learns in imagination</b>: thousands of rollouts inside the model, no real environment steps. This is the Dreamer family (Hafner et al.).'
    }, 'Click a block. Model-based RL trades environment samples for compute — and for the risk that the policy exploits the model’s mistakes.');
  };

  // ============================================================== Step 17: the LLM pipeline and the token MDP
  F.llmpipeline = function (el) {
    var W = 680, H = 250, s = '';
    var S = [['pre', 'pretraining', 'predict the next token', 'trillions of tokens of text', 'k1'], ['sft', 'supervised fine-tuning', 'imitate good answers', '10k – 1M demonstrations', 'k2'], ['pref', 'preference tuning', 'RLHF or DPO', 'pairs: this answer > that one', 'k6'], ['rlvr', 'RL with verifiable rewards', 'GRPO / PPO on checkable tasks', 'maths, code, puzzles', 'k3']];
    S.forEach(function (st, i) {
      var x = 10 + i * 168;
      s += '<g class="hot" data-k="' + st[0] + '">' + r(x, 50, 150, 110, st[4], 10) + t(x + 75, 76, st[1], 'h mid') + t(x + 75, 100, st[2], 'sm mid') + t(x + 75, 140, st[3], 'sm mid') + '</g>';
      if (i < 3) s += arrow(x + 151, 105, x + 166, 105);
    });
    s += p('M10 186 H160', 'ln') + t(85, 202, 'self-supervised', 'sm mid') + p('M178 186 H328', 'ln') + t(253, 202, 'supervised (behaviour cloning)', 'sm mid') + p('M346 186 H664', 'ac') + t(505, 202, 'reinforcement learning — the model is the policy', 'sm mid acc');
    s += t(10, 30, 'base model', 'sm') + t(178, 30, 'instruct model', 'sm') + t(514, 30, 'reasoning model', 'sm');
    s += t(340, 236, 'post-training = everything after pretraining', 'sm mid');
    el.innerHTML = svg(W, H, s, 'How a modern LLM is trained');
    hot(el, {
      pre: '<b>Pretraining.</b> Next-token prediction on web text, books and code. This is where knowledge and skill come from; it costs almost all of the compute. The result completes text but does not follow instructions.' + link('14_llm_training'),
      sft: '<b>SFT.</b> Fine-tune on (prompt, good answer) pairs written or curated by people. Same loss as pretraining, applied only to the answer tokens. Cheap and stable, but the model can only be as good as the demonstrations.' + link('14_llm_training'),
      pref: '<b>Preference tuning.</b> People (or an AI judge) compare two answers. RLHF trains a reward model on those comparisons and optimises it with PPO; DPO skips the reward model and trains on the pairs directly.' + link('15_rlhf'),
      rlvr: '<b>RL with verifiable rewards.</b> For tasks with a checkable answer — a maths result, passing unit tests — the reward is a program, not a model. GRPO-style training on such tasks produced the long chains of thought of reasoning models.' + link('17_grpo_reasoning')
    }, 'Click a stage. Everything from the third box on is reinforcement learning.');
  };
  F.tokenmdp = function (el) {
    var W = 680, H = 240, s = '', toks = ['The', ' answer', ' is', ' 4', '2', '.', '⟨eos⟩'];
    s += r(10, 20, 170, 46, 'k1', 8) + t(95, 40, 'prompt: “What is 6 × 7?”', 'sm mid') + t(95, 56, 'state S₀', 'h mid');
    var x = 196;
    toks.forEach(function (tk, i) {
      var w = Math.max(40, tk.length * 9 + 14);
      s += r(x, 20, w, 46, i === toks.length - 1 ? 'k3' : 'k6', 8) + t(x + w / 2, 47, tk.replace(/^ /, '␣'), 'h mid') + t(x + w / 2, 82, 'A' + subs(i), 'sm mid');
      x += w + 6;
    });
    function subs(i) { return ['₀', '₁', '₂', '₃', '₄', '₅', '₆'][i]; }
    s += p('M196 96 H' + (x - 6), 'ln2') + t(196, 112, 'each action = one token; the state = prompt + every token so far', 'sm');
    s += r(10, 136, 660, 90, 'bk', 10);
    s += t(24, 160, 'reward', 'h') + t(100, 160, 'usually 0 for every token, then one number at the end:', 'sm');
    s += t(100, 178, '· a reward model’s score (RLHF)   · 1 if the answer is right, else 0 (RLVR)', 'sm');
    s += t(24, 204, 'KL', 'h') + t(100, 204, 'a per-token penalty for drifting from the reference model:  −β · log(π(token) / π_ref(token))', 'sm');
    el.innerHTML = svg(W, H, s, 'Text generation as a Markov decision process');
    note(el, 'An LLM generating an answer is an agent: the <b>policy</b> is the network’s next-token distribution, an <b>episode</b> is one answer, and the transition is trivial — append the token. Everything hard is in the <b>reward</b>, which arrives only at the end. That makes it a sparse-reward, credit-assignment problem over hundreds or thousands of steps.');
  };

  // ============================================================== Step 18: RLHF and DPO
  F.rlhf = function (el) {
    var W = 680, H = 270, s = '';
    s += r(10, 10, 210, 250, 'bk', 10) + t(115, 32, '1 · supervised fine-tuning', 'h mid') + box(30, 50, 170, 50, 'human demos', 'prompt → ideal answer', 'k2', 'demo') + arrow(115, 100, 115, 128) + box(30, 130, 170, 50, 'SFT model', 'π_SFT', 'k1', 'sft');
    s += r(235, 10, 210, 250, 'bk', 10) + t(340, 32, '2 · reward model', 'h mid') + box(255, 50, 170, 50, 'human rankings', 'answer A > answer B', 'k2', 'rank') + arrow(340, 100, 340, 128) + box(255, 130, 170, 50, 'reward model', 'r_φ(x, y) → a number', 'k6', 'rm');
    s += r(460, 10, 210, 250, 'bk', 10) + t(565, 32, '3 · RL (PPO)', 'h mid') + box(480, 50, 170, 50, 'policy writes answers', 'to new prompts', 'k3', 'roll') + arrow(565, 100, 565, 128) + box(480, 130, 170, 50, 'maximise', 'r_φ − β·KL(π ‖ π_SFT)', 'acb', 'ppo');
    s += arrow(200, 155, 253, 155) + t(226, 148, 'init', 'sm mid') + arrow(425, 155, 478, 155, 'ac') + t(452, 148, 'scores', 'sm mid acc');
    s += curveArrow(115, 184, 520, 186, -40, 'ln dash') + t(320, 236, 'π_SFT is also the starting policy and the KL reference', 'sm mid');
    el.innerHTML = svg(W, H, s, 'The three stages of RLHF');
    hot(el, {
      demo: '<b>Demonstrations.</b> InstructGPT used about 13,000 prompts with labeller-written answers.',
      sft: '<b>The SFT model</b> is the starting point for everything that follows.',
      rank: '<b>Comparisons.</b> Labellers ranked 4–9 model answers per prompt (about 33,000 prompts), giving many pairwise preferences.',
      rm: '<b>The reward model</b> is the SFT model with its token head replaced by a single scalar output, trained so the preferred answer scores higher (the Bradley–Terry loss).' + link('15_rlhf'),
      roll: '<b>Rollouts.</b> The policy answers fresh prompts; the reward model scores each finished answer.',
      ppo: '<b>PPO with a KL penalty.</b> Maximise the reward model’s score while staying close to the SFT model, so the policy cannot drift into text the reward model was never trained to judge.' + link('15_rlhf')
    }, 'The InstructGPT recipe (Ouyang et al., 2022). Click a block.');
  };
  F.overopt = function (el) {
    var W = 620, H = 240, s = '', P = plot(50, 20, 540, 170, [0, 10], [0, 1.05]);
    s += P.axes;
    var proxy = [], gold = [];
    for (var i = 0; i <= 100; i++) { var d = i / 10, k = Math.sqrt(d); proxy.push([P.x(d), P.y(0.1 + 0.3 * k)]); gold.push([P.x(d), P.y(Math.max(0, 0.1 + 0.42 * k - 0.12 * d))]); }
    s += '<path class="curve" d="' + poly(proxy) + '"/><path class="curve3" d="' + poly(gold) + '"/>';
    s += t(P.x(9.6), P.y(0.1 + 0.3 * Math.sqrt(9.6)) - 8, 'reward model’s score (what we optimise)', 'sm end acc');
    s += t(P.x(9.6), P.y(0.1 + 0.42 * Math.sqrt(9.6) - 0.12 * 9.6) + 16, 'true quality (what we wanted)', 'sm end t3');
    var best = Math.pow(0.42 / 0.24, 2);
    s += p('M' + P.x(best) + ' 20 V190', 'ln2 dash') + t(P.x(best), 206, 'stop here', 'sm mid');
    s += t(320, 232, 'how far the policy has moved from the reference (KL) →', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Reward model over-optimisation');
    note(el, 'A schematic of what Gao, Schulman &amp; Hilton (2023) measured: as the policy is optimised harder against a learned reward model, the proxy score keeps rising, while the score from a better “gold” judge rises and then falls. The policy has found the reward model’s blind spots — <b>reward hacking</b>. The KL penalty and early stopping are the defences.');
  };
  F.dpo = function (el) {
    var W = 660, H = 250, s = '';
    s += r(10, 14, 300, 70, 'k3', 8) + t(160, 38, 'chosen answer y_w', 'h mid') + t(160, 58, 'log π_θ(y_w|x) − log π_ref(y_w|x) = +2.0', 'sm mid');
    s += r(10, 100, 300, 70, 'k5', 8) + t(160, 124, 'rejected answer y_l', 'h mid') + t(160, 144, 'log π_θ(y_l|x) − log π_ref(y_l|x) = −3.0', 'sm mid');
    s += arrow(312, 50, 360, 90) + arrow(312, 134, 360, 104);
    var d = C.dpoLoss(0.1, 2, -3);
    s += r(362, 66, 130, 60, 'bx', 8) + t(427, 90, 'β × difference', 'sm mid') + t(427, 110, '0.1 × 5.0 = ' + d.margin.toFixed(2), 'h mid');
    s += arrow(492, 96, 518, 96) + r(520, 56, 130, 80, 'acb', 8) + t(585, 80, 'loss = −log σ(·)', 'sm mid') + t(585, 102, d.loss.toFixed(3), 'lg mid') + t(585, 122, '(ln 2 = 0.693 at start)', 'sm mid');
    s += t(10, 200, 'The gradient raises the chosen answer’s probability and lowers the rejected one’s — relative to the reference model,', 'sm');
    s += t(10, 216, 'weighted by how wrong the model currently is: σ(−margin) = ' + (1 - d.prob).toFixed(3) + '. No reward model, no sampling, no PPO.', 'sm');
    el.innerHTML = svg(W, H, s, 'The DPO loss for one preference pair');
    note(el, '<b>DPO</b> (Rafailov et al., 2023) shows that the KL-regularised RLHF objective has a closed-form optimal policy, and that the reward can be written as β·log(π/π_ref). Substitute that into the Bradley–Terry preference loss and the reward model disappears: preference tuning becomes a classification loss on log-probability ratios.');
  };

  // ============================================================== Step 19: GRPO — a group of answers
  F.grpo = function (el) {
    var ok = [1, 0, 0, 1, 1, 0, 0, 0], W = 680, H = 266, s = '';
    function draw() {
      var A = C.groupAdvantages(ok, 'grpo'), m = C.mean(ok);
      s = r(10, 90, 120, 70, 'k1', 8) + t(70, 118, 'one prompt', 'h mid') + t(70, 136, '“If 3x + 5 = 20 …”', 'sm mid');
      ok.forEach(function (v, i) {
        var y = 14 + i * 30;
        s += p('M130 125 L170 ' + (y + 12), 'ln2') + '<g class="hot tog" data-i="' + i + '">' + r(172, y, 150, 24, v ? 'k3' : 'k5', 5) + t(182, y + 16, 'answer ' + (i + 1) + (v ? ' · x = 5 ✓' : ' · x = 8 ✗'), 'sm') + '</g>';
        s += t(342, y + 16, 'r = ' + v, 'sm');
        var bw = A[i] * 70;
        s += p('M520 ' + y + ' V' + (y + 24), 'ln2') + r(bw >= 0 ? 520 : 520 + bw, y + 4, Math.abs(bw), 16, A[i] > 0 ? 'k3' : A[i] < 0 ? 'k5' : 'bx', 3) + t(bw >= 0 ? 526 + bw : 514 + bw, y + 16, fx(A[i]), 'sm' + (bw >= 0 ? '' : ' end'));
      });
      s += t(342, 256, 'group: mean ' + m.toFixed(3) + ' · std ' + C.std(ok).toFixed(3), 'sm') + t(660, 256, 'advantage = (r − mean) / std', 'sm end acc');
      el.querySelector('.gbox').innerHTML = svg(W, H, s, 'GRPO advantages for a group of eight answers');
      el.querySelectorAll('.tog').forEach(function (g) { g.addEventListener('click', function () { var i = +g.getAttribute('data-i'); ok[i] = 1 - ok[i]; draw(); }); });
      var all = ok.every(function (v) { return v === ok[0]; });
      note(el, all ? '<b>Every answer got the same reward, so every advantage is zero: this prompt teaches nothing.</b> That is why GRPO pipelines filter out prompts that are always or never solved.' :
        'Sample 8 answers to the same prompt, grade each with a program, and compare each answer with its <b>own group</b>: right answers get a positive advantage, wrong ones negative. The group mean plays the role of the critic — no value network needed. Click an answer to flip its grade.');
    }
    el.innerHTML = '<div class="gbox"></div>';
    draw();
  };
  F.rlvr = function (el) {
    var W = 680, H = 210, s = '';
    s += box(10, 70, 110, 60, 'prompt', 'from the dataset', 'k1', 'pr') + box(150, 70, 130, 60, 'policy samples G', 'G = 8–16 answers', 'k6', 'smp');
    s += box(310, 70, 110, 60, 'verifier', 'a program, not a model', 'k3', 'ver') + box(450, 70, 100, 60, 'group', 'advantages', 'k2', 'adv') + box(580, 70, 90, 60, 'update', 'clipped, ± KL', 'acb', 'upd');
    s += arrow(120, 100, 148, 100) + arrow(280, 100, 308, 100) + arrow(420, 100, 448, 100) + arrow(550, 100, 578, 100);
    s += curveArrow(625, 132, 215, 132, -45, 'ac dash') + t(420, 196, 'repeat with the updated policy (online, on-policy)', 'sm mid acc');
    s += t(365, 54, 'answer = 5?  tests pass?  format ok?', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Reinforcement learning with verifiable rewards');
    hot(el, {
      pr: '<b>Prompts</b> with a known answer: GSM8K and MATH problems, coding tasks with tests, logic puzzles.',
      smp: '<b>Sampling</b> is most of the cost: generating G long answers per prompt. Production pipelines use a fast inference engine (vLLM, SGLang) for this step.',
      ver: '<b>The verifier</b> extracts the final answer and checks it. Typical rewards: 1 for correct, 0 otherwise, plus a small reward for the right output format. Programs are hard to hack — though not impossible.',
      adv: '<b>Group-relative advantages</b>: compare each answer with the others for the same prompt (GRPO), or with the mean of the others (RLOO).',
      upd: '<b>The update</b> is PPO’s clipped objective with these advantages, usually with a small or zero KL penalty.' + link('17_grpo_reasoning')
    }, 'Click a block. This loop, run long enough on hard problems, is what taught models such as DeepSeek-R1 to reason at length.');
  };

  // ============================================================== Ch 17: sharpening versus reach; loss aggregation
  F.passk = function (el) {
    var gain = 2, shift = 3, KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
    var c = ctl(el, '<label>RL stretches log-odds × <output class="o-g"></output> <input type="range" min="0.5" max="3" step="0.25" value="2" data-r="g"></label>' +
      '<label>and shifts them by <output class="o-b"></output> <input type="range" min="-1" max="4" step="0.5" value="3" data-r="b"></label>' +
      '<button class="lb" data-p="sharp">sharpen</button><button class="lb" data-p="shift">genuine gain</button>');
    var box = document.createElement('div'); el.insertBefore(box, c);
    function draw() {
      var W = 660, H = 250, P = plot(54, 16, 560, 190, [0, 10], [0, 1]), s = P.axes, b = [], q = [];
      KS.forEach(function (k, i) { b.push([P.x(i), P.y(C.passAtK(1, 0, k))]); q.push([P.x(i), P.y(C.passAtK(gain, shift, k))]); s += t(P.x(i), 222, String(k), 'sm mid'); });
      [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { s += t(46, P.y(v) + 4, v.toFixed(2), 'sm end'); });
      s += '<path class="curve2" d="' + poly(b) + '"/><path class="curve" d="' + poly(q) + '"/>';
      var x = C.passCross(gain, shift, 1024);
      if (x) { var xi = Math.log(x) / Math.LN2; s += p('M' + P.x(xi) + ' 16 V206', 'ac dash') + t(P.x(xi) + 4, 30, 'base overtakes at k = ' + x, 'sm acc'); }
      var y0b = P.y(C.passAtK(1, 0, 1)), y0r = P.y(C.passAtK(gain, shift, 1)), up = y0r < y0b;
      s += t(334, 244, 'k = number of samples per question (log scale) →', 'sm mid') + t(62, y0r + (up ? -8 : 16), 'after RL', 'sm acc') + t(62, y0b + (up ? 16 : -8), 'base', 'sm t1');
      box.innerHTML = svg(W, H, s, 'pass@k of a base model and an RL-tuned model');
      c.querySelector('.o-g').textContent = gain; c.querySelector('.o-b').textContent = (shift >= 0 ? '+' : '−') + Math.abs(shift);
      note(el, 'pass@1: base ' + C.passAtK(1, 0, 1).toFixed(3) + ' → after RL ' + C.passAtK(gain, shift, 1).toFixed(3) + '. pass@1024: base ' + C.passAtK(1, 0, 1024).toFixed(3) + ' → after RL ' + C.passAtK(gain, shift, 1024).toFixed(3) + '. ' +
        (x ? '<b>Sharpening</b>: RL made the questions it could already solve more reliable, and gave up on the hardest ones — so with enough samples the base model solves more.' : '<b>No crossover</b>: every question got easier, so RL wins at every k. This is what “RL taught the model something new” looks like on a pass@k plot.'));
    }
    c.addEventListener('input', function (e) { var k = e.target.getAttribute('data-r'); if (k === 'g') gain = +e.target.value; if (k === 'b') shift = +e.target.value; draw(); });
    c.addEventListener('click', function (e) { var m = e.target.getAttribute('data-p'); if (!m) return; gain = m === 'sharp' ? 2 : 1; shift = m === 'sharp' ? 3 : 1; c.querySelector('[data-r=g]').value = gain; c.querySelector('[data-r=b]').value = shift; draw(); });
    draw();
  };
  F.lossagg = function (el) {
    var L = [50, 500, 50, 500], A = [0.5, 0.5, -0.5, -0.5], names = ['right · short', 'right · long', 'wrong · short', 'wrong · long'], mode = 'sample';
    var c = ctl(el, '<button class="lb" data-m="sample">sample mean (GRPO)</button><button class="lb" data-m="token">token mean (DAPO)</button><button class="lb" data-m="const">constant (Dr. GRPO)</button>');
    var box = document.createElement('div'); el.insertBefore(box, c);
    function draw() {
      var w = C.aggWeights(L, A, mode, 1024), mx = 2.5e-3, s = '', W = 660, H = 232;
      s += t(260, 16, 'gradient weight on each token', 'sm mid') + t(540, 16, 'total weight on the answer', 'sm mid');
      names.forEach(function (n, i) {
        var y = 30 + i * 46, tok = w[i] / mx * 100, tot = w[i] * L[i] / 0.25 * 100;
        s += t(10, y + 20, n, 'h') + t(10, y + 34, L[i] + ' tokens', 'sm');
        s += p('M260 ' + (y + 2) + ' V' + (y + 38), 'ln2') + r(tok >= 0 ? 260 : 260 + tok, y + 10, Math.abs(tok), 18, w[i] > 0 ? 'k3' : 'k5', 3);
        s += p('M540 ' + (y + 2) + ' V' + (y + 38), 'ln2') + r(tot >= 0 ? 540 : 540 + tot, y + 10, Math.abs(tot), 18, w[i] > 0 ? 'k3' : 'k5', 3);
      });
      s += t(330, 222, 'one group: two right and two wrong answers, advantages ±0.5', 'sm mid');
      box.innerHTML = svg(W, H, s, 'Per-token and per-answer gradient weights under three loss aggregations');
      c.querySelectorAll('.lb').forEach(function (b) { b.classList.toggle('on', b.getAttribute('data-m') === mode); });
      note(el, mode === 'sample' ? '<b>Sample mean</b>: every answer gets the same total weight, so each token of a long answer counts 10× less. A long <i>wrong</i> answer is punished 10× more gently per token than a short one — the length bias.' :
        mode === 'token' ? '<b>Token mean</b>: every token in the batch counts the same, so long answers carry weight in proportion to their length. Long wrong answers are no longer let off lightly.' :
        '<b>Constant normaliser</b>: divide by a fixed token budget. Per-token weights are equal and do not depend on what else is in the batch, which keeps the gradient unbiased up to a constant.');
    }
    c.addEventListener('click', function (e) { var m = e.target.getAttribute('data-m'); if (m) { mode = m; draw(); } });
    draw();
  };

  // ============================================================== Ch 20: when the mean box hits nothing
  F.ambigbox = function (el) {
    var picks = { l2: [4, 'L2 regression: the mean box'], wide: [6, 'RL on hits: the wide mode'], narrow: [2, 'RL on hits: the narrow mode'] }, mode = 'l2';
    var c = ctl(el, '<button class="lb" data-m="l2">L2 answer</button><button class="lb" data-m="wide">RL → wide</button><button class="lb" data-m="narrow">RL → narrow</button>');
    var box = document.createElement('div'); el.insertBefore(box, c);
    function draw() {
      var W = 680, H = 220, x0 = 130, u = 60, s = '', w = picks[mode][0];
      s += p('M' + x0 + ' 20 V180', 'ln2') + t(x0, 200, 'x = 0', 'sm mid');
      for (var k = 1; k <= 6; k++) s += p('M' + (x0 + k * u) + ' 176 V184', 'ln2') + t(x0 + k * u, 200, String(k), 'sm mid');
      C.AMBIG_GT.forEach(function (g, i) {
        var y = 30 + i * 48, v = C.iou1d(w, g), hit = v >= 0.7;
        s += t(10, y + 16, 'annotation ' + (i + 1), 'h') + r(x0, y, g * u, 22, 'k1', 3) + t(x0 + g * u + 8, y + 16, 'IoU ' + v.toFixed(2) + (hit ? '  ✓ hit' : '  ✗ miss'), 'sm' + (hit ? ' t3' : ' t5'));
      });
      s += t(10, 150, 'prediction', 'h') + r(x0, 134, w * u, 22, 'acb', 3) + t(x0 + w * u + 8, 150, picks[mode][1], 'sm acc');
      box.innerHTML = svg(W, H, s, 'Two annotated boxes and one predicted box');
      c.querySelectorAll('.lb').forEach(function (b) { b.classList.toggle('on', b.getAttribute('data-m') === mode); });
      var m = (C.iou1d(w, 2) + C.iou1d(w, 6)) / 2, hits = ((C.iou1d(w, 2) >= 0.7) + (C.iou1d(w, 6) >= 0.7)) / 2;
      note(el, 'Mean IoU ' + m.toFixed(3) + ', hits at IoU ≥ 0.7: ' + Math.round(hits * 100) + '%. ' + (mode === 'l2' ? 'The squared-error optimum is the <b>average</b> of the two annotations — a box that matches neither. The metric never rewards it.' : 'Optimising the metric itself commits to <b>one</b> of the plausible boxes, and is right half the time.'));
    }
    c.addEventListener('click', function (e) { var m = e.target.getAttribute('data-m'); if (m) { mode = m; draw(); } });
    draw();
  };

  // ============================================================== Ch 18: the hands-on recipe
  F.ptrecipe = function (el) {
    var W = 680, H = 240, s = '';
    s += box(10, 80, 120, 70, 'small instruct model', 'Qwen2.5-0.5B-Instruct', 'k1', 'base');
    s += box(160, 20, 130, 60, 'optional: SFT', 'LoRA, format examples', 'k2', 'sft') + box(160, 150, 130, 60, 'optional: DPO', 'preference pairs', 'k6', 'dpo');
    s += box(320, 80, 150, 70, 'GRPO on GSM8K', 'reward = correct + format', 'k3', 'grpo');
    s += box(500, 80, 170, 70, 'evaluate', 'held-out accuracy, pass@k', 'acb', 'eval');
    s += arrow(130, 106, 158, 56) + arrow(130, 124, 158, 176) + arrow(290, 56, 318, 104) + arrow(290, 176, 318, 128) + arrow(130, 115, 318, 115, 'ln dash') + arrow(470, 115, 498, 115, 'ac');
    s += t(340, 232, 'one 24 GB GPU · TRL · LoRA keeps the reference model free', 'sm mid');
    el.innerHTML = svg(W, H, s, 'The post-training recipe in chapter 18');
    hot(el, {
      base: '<b>Start from an instruct model</b> that already follows the format roughly. RL can only reinforce behaviour the model sometimes produces.',
      sft: '<b>SFT (optional)</b> if the model rarely uses your answer format. A few hundred examples are enough to teach a format.',
      dpo: '<b>DPO (optional)</b> if you have preference data — e.g. for tone, safety or style rather than correctness.',
      grpo: '<b>GRPO</b> with programmatic rewards: extract the number after “####” or inside \\boxed{}, compare with the reference.',
      eval: '<b>Evaluate on held-out problems</b> with fixed decoding settings, several seeds, and the same answer extractor. Watch for reward going up while accuracy does not.'
    }, 'Click a block. Chapter 18 walks through every stage with code.');
  };

  // ============================================================== Step 20 / Ch 19: encoders and augmentation
  F.impala = function (el) {
    var W = 680, H = 220, s = '', x = 10;
    s += r(x, 70, 70, 70, 'k1', 6) + t(x + 35, 102, 'image', 'h mid') + t(x + 35, 118, '3×64×64', 'sm mid'); x += 80;
    [16, 32, 32].forEach(function (c, i) {
      s += arrow(x, 105, x + 14, 105); x += 16;
      s += '<g class="hot" data-k="stack">' + r(x, 40, 150, 130, 'bk', 8) + t(x + 75, 58, 'stack ' + (i + 1) + ' · ' + c + ' channels', 'h mid');
      s += r(x + 10, 70, 130, 22, 'k6', 4) + t(x + 75, 85, 'conv 3×3 → max-pool /2', 'sm mid');
      s += r(x + 10, 98, 130, 26, 'k2', 4) + t(x + 75, 115, 'residual block', 'sm mid') + r(x + 10, 130, 130, 26, 'k2', 4) + t(x + 75, 147, 'residual block', 'sm mid') + '</g>';
      x += 150;
    });
    s += arrow(x, 105, x + 14, 105) + '<g class="hot" data-k="head">' + r(x + 16, 80, 64, 50, 'k3', 6) + t(x + 48, 102, 'FC 256', 'h mid') + t(x + 48, 118, '→ π, V', 'sm mid') + '</g>';
    s += t(340, 200, '64 → 32 → 16 → 8 spatial · about 0.6 M parameters with a 256-unit head', 'sm mid');
    el.innerHTML = svg(W, H, s, 'The IMPALA ResNet encoder');
    hot(el, {
      stack: '<b>Each stack:</b> a 3×3 convolution, a 3×3 max-pool with stride 2, then two residual blocks (ReLU → conv → ReLU → conv, plus the skip). The design from Espeholt et al. (2018), and still the default pixel encoder for Procgen and many robotics papers.',
      head: '<b>The head:</b> flatten, ReLU, one fully connected layer of 256 units, then the policy and value outputs.'
    }, 'A small ResNet. On Procgen it generalises far better than the Nature CNN — depth and residual connections matter in RL just as in classification.');
  };
  F.augment = function (el) {
    var W = 680, H = 220, s = '';
    function scene(x, y, dx, dy, lab) {
      var o = r(x, y, 120, 120, 'bx', 4) + '<g transform="translate(' + (x + dx) + ' ' + (y + dy) + ')">' + r(40, 100, 40, 8, 'f1', 2) + circ(70, 40, 7, 'acf') + r(10, 10, 100, 10, 'f6', 2) + '</g>';
      return o + t(x + 60, y + 138, lab, 'sm mid');
    }
    s += scene(10, 20, 0, 0, 'observation 84×84');
    s += arrow(140, 80, 168, 80) + r(172, 12, 136, 136, 'bk', 4) + r(180, 20, 120, 120, 'bx', 4) + '<g transform="translate(180 20)">' + r(40, 100, 40, 8, 'f1', 2) + circ(70, 40, 7, 'acf') + r(10, 10, 100, 10, 'f6', 2) + '</g>' + t(240, 166, 'pad 4 pixels (replicate)', 'sm mid');
    s += arrow(312, 80, 340, 80);
    s += scene(344, 20, -4, 3, 'crop A') + scene(474, 20, 3, -4, 'crop B');
    s += t(614, 70, '…two views', 'sm') + t(614, 84, 'of one state', 'sm');
    s += t(340, 208, 'the policy and Q-function must give the same answer for every shifted view', 'sm mid acc');
    el.innerHTML = svg(W, H, s, 'Random-shift augmentation for RL from pixels');
    note(el, '<b>Random shift</b> (DrQ, RAD): pad the image by 4 pixels and crop back to 84 × 84 at a random offset. It is the most effective single trick for RL from pixels — Kostrikov et al. (2020) and Laskin et al. (2020) showed it lets a plain model-free agent match much more complex methods on the DeepMind Control Suite. Colour jitter and big crops, standard in classification, often <i>hurt</i>: position is the signal.');
  };

  // ============================================================== Step 20 / Ch 20: the map of RL in vision
  F.visionrl = function (el) {
    var W = 680, H = 300, s = '';
    function q(x, y, k, key, title, sub, ex) { return '<g class="hot" data-k="' + key + '">' + r(x, y, 325, 130, k, 10) + t(x + 162, y + 28, title, 'lg mid') + t(x + 162, y + 48, sub, 'sm mid') + t(x + 162, y + 100, ex, 'sm mid') + '</g>'; }
    s += q(10, 10, 'k3', 'see', '1 · RL that sees', 'a CNN is the policy’s eyes', 'Atari DQN · robot grasping · DrQ-v2');
    s += q(345, 10, 'k6', 'train', '2 · RL that trains a vision model', 'optimise a metric you cannot differentiate', 'SCST captioning · task rewards · hard attention');
    s += q(10, 150, 'k2', 'design', '3 · RL that designs or shrinks a CNN', 'the agent chooses architecture, augmentations, bits', 'NAS · AutoAugment · AMC · HAQ');
    s += q(345, 150, 'k1', 'gen', '4 · RL that aligns generative vision', 'image generators and VLMs as policies', 'DDPO · Diffusion-DPO · Visual-RFT');
    el.innerHTML = svg(W, H, s, 'Four ways RL meets computer vision');
    hot(el, {
      see: '<b>RL that sees.</b> The observation is an image and the policy contains a CNN encoder. What works: frame stacking, the IMPALA ResNet, random-shift augmentation, pretrained or self-supervised encoders, and keeping the critic’s gradient flowing into the encoder.' + link('19_rl_from_pixels'),
      train: '<b>RL that trains a vision model.</b> When the metric you care about is not differentiable — CIDEr for captions, mAP, a downstream success rate — treat the model as a policy and the metric as a reward. Self-critical sequence training and Pinto et al.’s “tuning computer vision models with task rewards” are the proven recipes.' + link('20_rl_for_vision_models'),
      design: '<b>RL that designs or compresses.</b> The agent outputs a sequence of decisions — layer types, augmentation policies, per-layer pruning ratios or bit-widths — and the reward is the resulting accuracy under a budget. Your model-optimisation work lives here.' + link('20_rl_for_vision_models'),
      gen: '<b>RL that aligns generative vision.</b> Denoising is a multi-step decision process, so policy gradients apply (DDPO); DPO has a diffusion version; and VLMs are post-trained with GRPO and verifiable rewards on detection and grounding tasks.' + link('20_rl_for_vision_models')
    }, 'Click a quadrant. Quadrant 1 is robotics’ half of the story; quadrants 2–4 are training’s half.');
  };
  F.scst = function (el) {
    var W = 680, H = 230, s = '';
    s += box(10, 80, 110, 60, 'image', '', 'k1', 'img') + box(150, 80, 120, 60, 'captioner', 'CNN/ViT + decoder', 'k6', 'cap');
    s += box(310, 20, 200, 50, 'sample: “a dog catches a frisbee”', '', 'k3', 'smp') + box(310, 150, 200, 50, 'greedy: “a dog in a park”', '', 'k2', 'grd');
    s += arrow(120, 110, 148, 110) + arrow(270, 100, 308, 46) + arrow(270, 120, 308, 174);
    s += t(530, 50, 'CIDEr = 1.12', 'h') + t(530, 180, 'CIDEr = 0.85', 'h');
    s += r(560, 90, 110, 50, 'acb', 8) + t(615, 112, 'advantage', 'sm mid') + t(615, 128, '+0.27', 'lg mid') + arrow(590, 60, 600, 88) + arrow(590, 170, 600, 142);
    s += t(340, 224, 'the model’s own greedy output is the baseline — no critic network', 'sm mid acc');
    el.innerHTML = svg(W, H, s, 'Self-critical sequence training');
    hot(el, {
      img: '<b>Input image.</b>', cap: '<b>The captioner</b> is the policy; each word is an action.',
      smp: '<b>A sampled caption</b> explores. Its reward is the evaluation metric itself (CIDEr), which cannot be back-propagated through.',
      grd: '<b>The greedy caption</b> is what the model would say at test time. Its score is the baseline: only samples that beat the model’s current best guess are reinforced.'
    }, 'Rennie et al. (2017). Click a block. Swap “caption” for “answer” and “CIDEr” for “is it correct?” and this is almost exactly GRPO’s idea, six years earlier.');
  };
  F.haq = function (el) {
    var res = C.bitSearch(4, 250, 9), opt = C.bitOptimum(4), u4 = C.bitEval([4, 4, 4, 4, 4, 4, 4], 4), W = 680, H = 250, s = '';
    var P = plot(60, 20, 600, 160, [0, 7], [0, 8.5]);
    s += P.axes;
    C.BIT_LAYERS.forEach(function (L, i) {
      var b = res.greedy[i], x = P.x(i) + 12, w = P.x(1) - P.x(0) - 24;
      s += r(x, P.y(b), w, P.y(0) - P.y(b), b >= 6 ? 'k6' : b >= 4 ? 'k2' : 'k5', 3) + t(x + w / 2, P.y(b) - 5, b + ' bit', 'sm mid');
      s += t(x + w / 2, 196, L.name, 'sm mid') + t(x + w / 2, 209, L.k >= 1000 ? (L.k / 1000).toFixed(1) + 'M' : L.k + 'k', 'sm mid');
    });
    [0, 2, 4, 6, 8].forEach(function (v) { s += t(54, P.y(v) + 4, String(v), 'sm end'); });
    s += p('M60 ' + P.y(4) + ' H660', 'ac dash') + t(P.x(5) + 14, P.y(4) - 5, 'uniform 4-bit', 'sm acc');
    s += t(60, 236, 'RL search: ' + res.greedyEval.acc.toFixed(1) + '% at ' + res.greedyEval.avgBits.toFixed(2) + ' bits/weight · uniform 4-bit: ' + u4.acc.toFixed(1) + '% · exhaustive best: ' + opt.acc.toFixed(1) + '%', 'sm');
    el.innerHTML = svg(W, H, s, 'Per-layer bit-widths found by an RL search');
    note(el, 'A toy version of HAQ (Wang et al., 2019) on a ResNet-like model with made-up sensitivities: a policy chooses a bit-width for each layer, the reward is accuracy minus a penalty for exceeding 4 bits per weight on average. It learns what a quantisation engineer learns by hand — keep the small, sensitive first and last layers wide, squeeze the huge middle blocks — and beats uniform 4-bit by ' + (res.greedyEval.acc - u4.acc).toFixed(1) + ' points at the same size. The Bench has the live version.');
  };

  // ============================================================== Step 21 / Ch 21: two worlds, the atlas, the timeline
  F.twoworlds = function (el) {
    var W = 680, H = 300, s = '';
    s += r(10, 10, 210, 280, 'k3', 12) + t(115, 34, 'robots & agents', 'lg mid t3');
    ['the agent is a controller', 'the world is physics or a game', 'continuous actions (torques)', 'dense or shaped rewards', 'millions–billions of steps', 'sim-to-real, safety, latency', 'PPO · SAC · TD3 · DQN', 'model-based, imitation'].forEach(function (x, i) { s += t(24, 62 + i * 26, '· ' + x, 'sm'); });
    s += r(460, 10, 210, 280, 'k6', 12) + t(565, 34, 'training models', 'lg mid t6');
    ['the agent is the model itself', 'the world is a prompt + a grader', 'discrete actions (tokens)', 'one reward at the end', 'thousands of prompts × samples', 'reward hacking, KL to a reference', 'PPO · GRPO · RLOO · DPO', 'SFT first; RM or verifier'].forEach(function (x, i) { s += t(474, 62 + i * 26, '· ' + x, 'sm'); });
    s += r(232, 40, 216, 220, 'k1', 12) + t(340, 64, 'shared core', 'lg mid t1');
    ['MDP: state, action, reward', 'return & discount', 'policy, value, advantage', 'Bellman equation', 'exploration', 'policy gradient', 'actor-critic, GAE', 'PPO’s clipped update'].forEach(function (x, i) { s += t(340, 92 + i * 21, x, 'sm mid'); });
    el.innerHTML = svg(W, H, s, 'The two worlds of reinforcement learning and their shared core');
    note(el, 'Every term in this guide carries one of these three colours. The centre column is the same mathematics in both worlds; the outer columns are what changes when the agent is a robot rather than a model being trained.');
  };
  F.atlas = function (el) {
    var W = 680, H = 360, s = '';
    function nd(x, y, w, txt, k, key) { return '<g class="hot" data-k="' + key + '">' + r(x, y, w, 34, k, 8) + t(x + w / 2, y + 21, txt, 'sm mid') + '</g>'; }
    s += nd(240, 10, 200, 'Do you have a reward signal?', 'bx', 'q1');
    s += nd(20, 80, 190, 'No: demonstrations', 'k2', 'demo') + nd(240, 80, 200, 'No: preferences (A > B)', 'k6', 'pref') + nd(470, 80, 190, 'Yes', 'bx', 'yes');
    s += arrow(300, 44, 120, 78) + arrow(340, 44, 340, 78) + arrow(380, 44, 560, 78);
    s += nd(20, 150, 190, 'behaviour cloning / SFT', 'k2', 'bc') + arrow(115, 114, 115, 148);
    s += nd(240, 150, 200, 'DPO (simple) · RLHF (PPO)', 'k6', 'dpo') + arrow(340, 114, 340, 148);
    s += nd(470, 150, 190, 'Can you interact?', 'bx', 'q2') + arrow(565, 114, 565, 148);
    s += nd(470, 220, 100, 'yes', 'bx', 'y2') + nd(585, 220, 85, 'no: offline', 'k2', 'off') + arrow(540, 184, 522, 218) + arrow(600, 184, 625, 218);
    s += nd(240, 220, 200, 'LLM + checkable answers', 'k6', 'llm') + arrow(468, 237, 442, 237);
    s += nd(240, 290, 200, 'GRPO / RLOO / PPO', 'k6', 'grpo') + arrow(340, 254, 340, 288);
    s += nd(470, 290, 90, 'discrete', 'k3', 'disc') + nd(570, 290, 100, 'continuous', 'k3', 'cont') + arrow(505, 254, 512, 288) + arrow(550, 254, 610, 288);
    s += t(515, 344, 'DQN or PPO', 'sm mid') + t(620, 344, 'SAC · TD3 · PPO', 'sm mid') + t(627, 272, 'CQL · IQL', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Choosing an algorithm');
    hot(el, {
      q1: 'Start here. A <b>reward</b> means any number you can compute for an outcome.',
      demo: 'Only examples of good behaviour: <b>imitate</b> them.', bc: '<b>Behaviour cloning</b> (robots) and <b>SFT</b> (LLMs) are the same thing. Add DAgger if you can query the expert.' + link('12_models_imitation_offline'),
      pref: 'Only comparisons: learn from <b>preferences</b>.', dpo: '<b>DPO</b> first: one stable loss, no sampling. <b>RLHF with PPO</b> when you need online exploration or a reusable reward model.' + link('16_dpo'),
      yes: 'You can score outcomes.', q2: 'Can the agent generate new experience, or only learn from logs?',
      off: '<b>Offline RL</b>: conservative methods (CQL, IQL) that refuse to trust actions the data never tried.' + link('12_models_imitation_offline'),
      y2: 'Online RL. What do the actions look like?', llm: 'The policy is a language or vision-language model and the reward is a verifier or a learned judge.',
      grpo: '<b>GRPO</b> or <b>RLOO</b>: no critic, group baselines, cheap. PPO with a value model when answers are very long or rewards are dense.' + link('17_grpo_reasoning'),
      disc: '<b>DQN family</b> when samples are expensive and you can replay; <b>PPO</b> when simulation is cheap and parallel.' + link('07_dqn'),
      cont: '<b>SAC/TD3</b> for sample efficiency on one robot; <b>PPO</b> with thousands of parallel simulators (legged robots).' + link('11_continuous_control')
    }, 'Click a box. The leaves are defaults, not laws — chapter 21 gives the reasons.');
  };
  // Ch 21: every algorithm is a fix — four families, left to right; click shows what each borrowed
  F.lineage = function (el) {
    var W = 680, H = 330, s = '', X = [10, 178, 346, 514], NW = 148, NH = 44;
    var lanes = [['value-based', 'k1'], ['policy gradient', 'k6'], ['continuous control', 'k3'], ['training models', 'k2']];
    var N = {
      ql: [0, 0, 'Q-learning', '1989 · tabular'], dqn: [0, 1, 'DQN', '2015 · replay, target net'], ddqn: [0, 2, 'Double DQN', '2016 · no overestimation'], rain: [0, 3, 'Rainbow', '2018 · six fixes'],
      rf: [1, 0, 'REINFORCE', '1992 · log π × return'], a2c: [1, 1, 'actor-critic, A2C', 'critic as the baseline'], trpo: [1, 2, 'TRPO', '2015 · KL trust region'], ppo: [1, 3, 'PPO', '2017 · clipped ratio'],
      ddpg: [2, 0, 'DDPG', '2016 · climb ∂Q/∂a'], td3: [2, 1, 'TD3', '2018 · twin critics'], sac: [2, 2, 'SAC', '2018 · maximum entropy'], drq: [2, 3, 'DrQ-v2', '2021 · from pixels'],
      rlhf: [3, 0, 'RLHF with PPO', '2017–22 · reward model'], dpo: [3, 1, 'DPO', '2023 · no reward model'], grpo: [3, 2, 'GRPO', '2024 · no critic'], drg: [3, 3, 'Dr. GRPO · DAPO', '2025 · bias fixes']
    };
    var from = { dqn: ['ql'], ddqn: ['dqn'], rain: ['ddqn', 'dqn'], a2c: ['rf'], trpo: ['a2c'], ppo: ['trpo'], ddpg: ['dqn', 'a2c'], td3: ['ddpg', 'ddqn'], sac: ['td3', 'a2c'], drq: ['ddpg'], rlhf: ['ppo'], dpo: ['rlhf'], grpo: ['rlhf', 'rf', 'ppo'], drg: ['grpo'] };
    lanes.forEach(function (L, i) { s += t(10, 18 + i * 78, L[0], 'sm ' + ['t1', 't6', 't3', 't2'][i]); });
    Object.keys(N).forEach(function (k) {
      var n = N[k], x = X[n[1]], y = 24 + n[0] * 78;
      s += '<g class="hot" data-k="' + k + '">' + r(x, y, NW, NH, lanes[n[0]][1], 8) + t(x + NW / 2, y + 18, n[2], 'h mid') + t(x + NW / 2, y + 34, n[3], 'sm mid') + '</g>';
      if (n[1] < 3) s += arrow(x + NW + 1, y + NH / 2, x + NW + 19, y + NH / 2);
    });
    s += t(340, 326, 'left to right, each repairs the failure of the one before · click to see what it borrowed', 'sm mid');
    el.innerHTML = svg(W, H, s, 'A family tree of RL algorithms');
    hot(el, {
      ql: '<b>Q-learning.</b> Learn Q(s, a) from the target r + γ max Q(s′, ·), off-policy, one table cell at a time. <i>Breaks</i> when the table is replaced by a network: correlated samples and a moving target.' + link('06_q_learning'),
      dqn: '<b>DQN.</b> <i>Fixes</i> the instability of Q-learning with networks: a replay buffer breaks correlations and reuses data; a frozen target network stops the target moving. <i>Leaves</i> an upward bias from the max.' + link('07_dqn'),
      ddqn: '<b>Double DQN.</b> <i>Fixes</i> maximisation bias: the online network chooses the next action, the target network scores it. One line of code.' + link('07_dqn'),
      rain: '<b>Rainbow.</b> Combines six fixes — double Q, dueling heads, prioritised replay, n-step returns, distributional values, noisy nets — and shows they add up.' + link('07_dqn'),
      rf: '<b>REINFORCE.</b> Push up the log-probability of each action in proportion to the return that followed. Works for any policy, any action space. <i>Breaks</i> on variance.' + link('08_policy_gradients'),
      a2c: '<b>Actor-critic.</b> <i>Fixes</i> variance: a learned value function supplies the baseline and the advantage (with GAE). Parallel environments (A2C) decorrelate the data. <i>Leaves</i> step size: one bad update can wreck the policy.' + link('09_actor_critic'),
      trpo: '<b>TRPO.</b> <i>Fixes</i> step size with a hard KL constraint between old and new policy, solved with conjugate gradients. Reliable but complicated.' + link('10_ppo'),
      ppo: '<b>PPO.</b> <i>Fixes</i> TRPO’s complexity: clip the probability ratio and take several first-order epochs on each batch. The default on-policy algorithm, for robots and for RLHF.' + link('10_ppo'),
      ddpg: '<b>DDPG.</b> Actor-critic for continuous actions: a deterministic actor climbs the critic’s gradient ∂Q/∂a. Borrows DQN’s replay buffer and target networks. <i>Breaks</i> on Q overestimation.' + link('11_continuous_control'),
      td3: '<b>TD3.</b> <i>Fixes</i> DDPG’s overestimation with Double DQN’s idea in a new form: the minimum of two critics, plus a delayed actor and smoothed targets.' + link('11_continuous_control'),
      sac: '<b>SAC.</b> <i>Fixes</i> brittle exploration: a stochastic policy maximises reward plus entropy, with the temperature tuned automatically. Keeps TD3’s twin critics. The off-policy default.' + link('11_continuous_control'),
      drq: '<b>DrQ-v2.</b> The same machinery from pixels: a DDPG-style learner with n-step returns, a CNN encoder trained by the critic and random-shift augmentation.' + link('19_rl_from_pixels'),
      rlhf: '<b>RLHF with PPO.</b> A reward model trained on human comparisons, then PPO on the language model with a KL penalty to the SFT model. <i>Costs</i> four models in memory and reward hacking.' + link('15_rlhf'),
      dpo: '<b>DPO.</b> <i>Fixes</i> RLHF’s machinery: the KL-regularised optimum gives the reward in closed form, so a classification-style loss on preference pairs replaces the reward model and PPO.' + link('16_dpo'),
      grpo: '<b>GRPO.</b> <i>Fixes</i> PPO’s critic cost for verifiable rewards: sample a group of answers per prompt and use the group’s mean as the baseline — REINFORCE’s idea with PPO’s clipping.' + link('17_grpo_reasoning'),
      drg: '<b>Dr. GRPO, DAPO and relatives.</b> <i>Fix</i> GRPO’s biases: length normalisation, standard-deviation scaling, entropy collapse (asymmetric clipping), groups with no signal (dynamic sampling).' + link('17_grpo_reasoning')
    }, 'Click an algorithm: the problem it fixed, and — outlined in its colour — the algorithms it borrowed from.');
    el.querySelectorAll('.hot').forEach(function (g) {
      g.addEventListener('click', function () {
        el.querySelectorAll('.hot.src').forEach(function (x) { x.classList.remove('src'); });
        (from[g.getAttribute('data-k')] || []).forEach(function (k) { var e = el.querySelector('.hot[data-k="' + k + '"]'); if (e) e.classList.add('src'); });
      });
    });
  };
  F.timeline = function (el) {
    var E = [[1957, 'Bellman: dynamic programming', 'core'], [1989, 'Watkins: Q-learning', 'core'], [1992, 'Williams: REINFORCE', 'core'], [1995, 'TD-Gammon plays at expert level', 'act'], [2015, 'DQN: human-level Atari from pixels', 'act'], [2016, 'AlphaGo beats Lee Sedol', 'act'], [2017, 'PPO · RLHF from human preferences', 'core'], [2018, 'SAC · TD3 · IMPALA', 'act'], [2019, 'one robot hand solves a Rubik’s cube', 'act'], [2022, 'InstructGPT / ChatGPT: RLHF at scale', 'train'], [2023, 'DPO', 'train'], [2024, 'GRPO (DeepSeekMath) · o1', 'train'], [2025, 'DeepSeek-R1: reasoning from RL', 'train']];
    var W = 680, H = 420, s = '';
    s += p('M90 14 V408', 'ln');
    E.forEach(function (e, i) {
      var y = 24 + i * 30, k = e[2] === 'core' ? 'f1' : e[2] === 'act' ? 'f3' : 'f6';
      s += circ(90, y, 6, k) + t(78, y + 4, String(e[0]), 'h end') + t(104, y + 4, e[1], 'sm');
    });
    el.innerHTML = svg(W, H, s, 'A short history of reinforcement learning');
    note(el, 'Blue: shared foundations. Green: robots and agents. Purple: training models. For decades RL meant games and robots; since 2022 its most visible use is post-training language models.');
  };

  // ============================================================== Step 21 / Ch 22: practice
  F.wrapper = function (el) {
    var W = 680, H = 200, s = '', L = [['raw env', 'RGB 210×160', 'k3'], ['frame-skip 4', 'max of last 2', 'bx'], ['grey + resize', '84×84', 'bx'], ['frame-stack', '4×84×84', 'bx'], ['clip / normalise', 'rewards, obs', 'bx'], ['agent', 'CNN policy', 'k6']];
    L.forEach(function (l, i) { var x = 10 + i * 112; s += r(x, 60, 98, 64, l[2], 8) + t(x + 49, 88, l[0], 'h mid') + t(x + 49, 104, l[1], 'sm mid'); if (i < L.length - 1) s += arrow(x + 99, 92, x + 110, 92); });
    s += t(340, 30, 'wrappers: the data pipeline of RL', 'h mid') + t(340, 160, 'every wrapper changes what the agent sees — log them like you log your torchvision transforms', 'sm mid');
    el.innerHTML = svg(W, H, s, 'A stack of environment wrappers for Atari');
    note(el, 'In Gymnasium each of these is a <b>wrapper</b> around the environment (e.g. <code>AtariPreprocessing</code>, <code>FrameStackObservation</code>, <code>NormalizeReward</code>). Bugs here are silent: the agent still trains, just badly. Always render what the agent actually receives.');
  };
  F.seedcurves = function (el) {
    var W = 660, H = 240, s = '', P = plot(50, 16, 580, 180, [0, 100], [0, 1]);
    s += P.axes;
    function runs(level, seed, cls) {
      var rnd = C.rng(seed), out = '', fin = [];
      for (var k = 0; k < 8; k++) {
        var collapse = rnd() < 0.2, lv = level + 0.08 * C.gauss(rnd), pts = [], v = 0;
        for (var i = 0; i <= 100; i++) { var target = lv * (1 - Math.exp(-i / 22)); if (collapse && i > 60) target *= Math.max(0.25, 1 - (i - 60) / 30); v = 0.85 * v + 0.15 * (target + 0.04 * C.gauss(rnd)); pts.push([P.x(i), P.y(Math.max(0, Math.min(1, v)))]); }
        out += '<path class="' + cls + '" style="opacity:.55;stroke-width:1.2" d="' + poly(pts) + '"/>'; fin.push(v);
      }
      return { svg: out, fin: fin };
    }
    var A = runs(0.78, 5, 'curve'), B = runs(0.72, 8, 'curve2');
    s += A.svg + B.svg + t(56, 30, 'algorithm A (orange) vs B (blue), 8 seeds each', 'sm') + t(340, 230, 'environment steps →', 'sm mid');
    el.innerHTML = svg(W, H, s, 'Learning curves from several seeds');
    note(el, 'Same code, same hyper-parameters, different random seeds. Final mean: A ' + C.mean(A.fin).toFixed(2) + ', B ' + C.mean(B.fin).toFixed(2) + '; IQM: A ' + C.iqm(A.fin).toFixed(2) + ', B ' + C.iqm(B.fin).toFixed(2) + '. With one seed each you could “show” either one is better. Report many seeds, the interquartile mean and a confidence interval (Agarwal et al., 2021).');
  };
  F.diagnostics = function (el) {
    var W = 680, H = 250, s = '', M = [['policy entropy', function (x) { return 1 - 0.55 * x; }, function (x) { return x < 0.3 ? 1 - 0.5 * x : Math.max(0.03, 0.85 - 2.6 * (x - 0.3)); }],
      ['approx KL per update', function (x) { return 0.35 + 0.08 * Math.sin(x * 20); }, function (x) { return 0.3 + (x > 0.5 ? 0.6 * Math.abs(Math.sin(x * 25)) : 0.05); }],
      ['clip fraction', function (x) { return 0.3 + 0.05 * Math.sin(x * 17); }, function (x) { return 0.3 + 0.55 * x; }],
      ['explained variance', function (x) { return 0.15 + 0.75 * (1 - Math.exp(-x * 4)); }, function (x) { return 0.2 - 0.3 * x + 0.05 * Math.sin(x * 15); }]];
    M.forEach(function (m, i) {
      var x0 = 10 + i * 168, P = plot(x0, 30, 150, 150, [0, 1], [-0.2, 1.1]), g = [], b = [];
      for (var k = 0; k <= 50; k++) { var x = k / 50; g.push([P.x(x), P.y(m[1](x))]); b.push([P.x(x), P.y(m[2](x))]); }
      s += t(x0 + 75, 20, m[0], 'h mid') + P.axes + '<path class="curve3" d="' + poly(g) + '"/><path class="curve4" d="' + poly(b) + '"/>';
    });
    s += t(10, 210, 'green: healthy', 'sm t3') + t(110, 210, 'red: something is wrong', 'sm t5') + t(10, 230, 'shapes are schematic — what matters is the pattern', 'sm');
    el.innerHTML = svg(W, H, s, 'PPO training diagnostics, healthy and unhealthy');
    note(el, '<b>Entropy</b> should fall gradually; a crash means the policy became deterministic too early (raise the entropy bonus, lower the learning rate). <b>Approximate KL</b> per update should be small (≈ 0.01–0.05); spikes mean steps are too big. A <b>clip fraction</b> climbing past ~0.3 says the same. <b>Explained variance</b> of the critic should rise towards 1; near zero or negative means the value function is useless and the advantages are noise.');
  };

  // ============================================================== Pathway map: the concept graph (chips coloured by world)
  F.cmap = function (el) {
    var src = document.getElementById('pwData'); if (!src) return;
    var D = JSON.parse(src.textContent), T = {}, stepOf = {}, needs = {}, kids = {}, core = {}, file = {};
    D.terms.forEach(function (x) { T[x.id] = x; });
    D.steps.forEach(function (st) { (st.concepts || []).forEach(function (c) { stepOf[c.id] = st.n; file[c.id] = st.file; needs[c.id] = c.needs || []; core[c.id] = !!c.core; (c.needs || []).forEach(function (n) { (kids[n] = kids[n] || []).push(c.id); }); }); });
    var name = function (id) { return (T[id] ? T[id].term : id).split(' (')[0]; };
    var WN = { core: 'shared foundation', act: 'robots & agents', train: 'training models' };
    var h = '<div class="cmap" id="cmap">';
    D.steps.forEach(function (st) {
      if (!st.concepts || !st.concepts.length) return;
      h += '<div class="cm-row"><h4><a href="' + RL.base + '/' + st.file + '.html"><span>step ' + st.n + '</span>' + esc(st.short) + '</a></h4><div class="cm-chips">';
      st.concepts.forEach(function (c) { var w = T[c.id] ? T[c.id].w : 'core'; h += '<button type="button" class="cm-chip w-' + w + (c.core ? ' core' : '') + '" data-id="' + c.id + '" title="' + esc(T[c.id] ? T[c.id].means : '') + '">' + esc(name(c.id)) + '</button>'; });
      h += '</div></div>';
    });
    el.innerHTML = h + '</div>';
    var map = el.querySelector('.cmap'), info = document.getElementById('cmInfo');
    function walk(id, graph) { var seen = {}, stck = [id]; while (stck.length) { var x = stck.pop(); (graph[x] || []).forEach(function (y) { if (!seen[y]) { seen[y] = 1; stck.push(y); } }); } return Object.keys(seen); }
    function lk(id) { return '<a href="' + RL.base + '/' + file[id] + '.html#c-' + id + '">' + esc(name(id)) + '</a>'; }
    function select(id) {
      var anc = walk(id, needs), dsc = walk(id, kids), A = {}, Dd = {}, P = {};
      anc.forEach(function (x) { A[x] = 1; }); dsc.forEach(function (x) { Dd[x] = 1; }); needs[id].forEach(function (x) { P[x] = 1; });
      map.classList.add('sel');
      map.querySelectorAll('.cm-chip').forEach(function (b) {
        var k = b.getAttribute('data-id');
        b.classList.toggle('me', k === id); b.classList.toggle('anc', !!A[k]); b.classList.toggle('par', !!P[k]); b.classList.toggle('dsc', !!Dd[k]);
      });
      var byStep = function (list) { return list.slice().sort(function (a, b) { return stepOf[a] - stepOf[b]; }); };
      var direct = needs[id].length ? byStep(needs[id]).map(lk).join(', ') : 'nothing — it is a starting point';
      var w = T[id] ? T[id].w : 'core';
      if (!info) return;
      info.innerHTML = '<b>' + esc(name(id)) + '</b> <span class="wtag w-' + w + '">' + WN[w] + '</span> · introduced in <a href="' + RL.base + '/' + file[id] + '.html#c-' + id + '">step ' + stepOf[id] + '</a>' + (core[id] ? ' · must-know' : '') +
        '<br>' + esc(T[id] ? T[id].means : '') +
        '<br><span class="ci-k ci-need">needs directly</span> ' + direct + ' <span class="ci-k ci-need">· ' + anc.length + ' ideas in all, back to step 1</span>' +
        '<br><span class="ci-k ci-unl">unlocks</span> ' + (dsc.length ? dsc.length + ' later ideas, first: ' + byStep(kids[id] || []).slice(0, 6).map(lk).join(', ') : 'nothing further on the pathway');
    }
    map.addEventListener('click', function (e) { var b = e.target.closest('.cm-chip'); if (b) select(b.getAttribute('data-id')); });
    var q = document.getElementById('cmQ'), coreBox = document.getElementById('cmCore'), wsel = document.getElementById('cmWorld');
    if (q) q.addEventListener('input', function () {
      var v = q.value.trim().toLowerCase(), first = null;
      map.querySelectorAll('.cm-chip').forEach(function (b) { var k = b.getAttribute('data-id'), hit = v && (name(k).toLowerCase().indexOf(v) !== -1 || k.indexOf(v) !== -1); b.classList.toggle('hit', !!hit); if (hit && !first) first = b; });
      if (first) { select(first.getAttribute('data-id')); first.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
    });
    if (coreBox) coreBox.addEventListener('change', function () { map.classList.toggle('coreonly', coreBox.checked); });
    if (wsel) wsel.addEventListener('change', function () { map.setAttribute('data-world', wsel.value); });
    if (location.hash && location.hash.indexOf('#cm-') === 0 && needs[location.hash.slice(4)]) select(location.hash.slice(4));
  };

  // ============================================================== boot
  function boot() {
    if (!C) return;
    document.querySelectorAll('.fig[data-fig]').forEach(function (el) {
      var f = F[el.getAttribute('data-fig')];
      if (f) { try { f(el); } catch (e) { el.textContent = 'Figure failed to draw: ' + e.message; } }
    });
  }
  window.RLFigs = F;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
