/* ==========================================================================
   Reinforcement Learning — site chrome (vanilla JS, no dependencies)
   appearance menu · trajectory navigator · read tracking + reset ·
   return-curve reading progress · figure numbering · paragraph indexes ·
   code bars with a theme menu · phrasebook popovers (with world tags) and
   the "Overheard" decoder · phrasebook filters · search palette.
   Everything degrades to plain HTML without JavaScript.
   ========================================================================== */
(function () {
  'use strict';
  var HW = window.RL || { base: '', path: '/', n: '', home: false, chapter: false, step: null, steps: [], chapters: [], paths: [] };
  var isStep = HW.step !== null && HW.step !== undefined;
  var doc = document.documentElement;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
    del: function (k) { try { localStorage.removeItem(k); } catch (e) {} }
  };
  var norm = function (p) { return (p || '/').replace(/\.html$/, '').replace(/\/index$/, '/').replace(/\/$/, '') || '/'; };
  var here = norm(HW.path);
  var chapterPaths = [];
  (HW.paths || []).forEach(function (p, i) { if (/^\d+$/.test(HW.chapters[i]) && +HW.chapters[i] > 0) chapterPaths.push(norm(p)); });
  var stepPaths = (HW.steps || []).map(function (f) { return norm('/' + f); });
  window.RLUI = { $: $, $$: $$, store: store };

  // ------------------------------------------------------- appearance
  var CODE_THEMES = [
    { v: 'auto', name: 'Match page', bg: 'var(--cd-bg)', fg: 'var(--cd-fg)' },
    { v: 'parchment', name: 'Parchment', bg: '#EEE6D6', fg: '#3B3328', k: '#9A3B2A', s: '#4F7A28', c: '#857A6A' },
    { v: 'porcelain', name: 'Porcelain', bg: '#F6F8FA', fg: '#1F2328', k: '#CF222E', s: '#0A3069', c: '#6E7781' },
    { v: 'solarized', name: 'Solarized', bg: '#FDF6E3', fg: '#586E75', k: '#859900', s: '#2AA198', c: '#93A1A1' },
    { v: 'nord', name: 'Nord', bg: '#2E3440', fg: '#D8DEE9', k: '#81A1C1', s: '#A3BE8C', c: '#6F7B94' },
    { v: 'gruvbox', name: 'Gruvbox', bg: '#282828', fg: '#EBDBB2', k: '#FB4934', s: '#B8BB26', c: '#928374' },
    { v: 'midnight', name: 'Midnight', bg: '#1E2127', fg: '#ABB2BF', k: '#C678DD', s: '#98C379', c: '#6B7280' },
    { v: 'monokai', name: 'Monokai', bg: '#272822', fg: '#F8F8F2', k: '#F92672', s: '#E6DB74', c: '#8F8A70' }
  ];
  var DEFAULTS = { theme: 'sepia', accent: 'auto', code: 'auto', size: 'm', prose: 'serif' };
  var prefs = Object.assign({}, DEFAULTS, store.get('rl-prefs', {}));
  var THEME_COLOR = { sepia: '#F2ECE0', light: '#FBFAF7', dark: '#19181A', blueprint: '#0E2A4C', arcade: '#07120A', amber: '#140C03', felt: '#0B2A21', neon: '#0D0720' };
  function applyPrefs() {
    Object.keys(DEFAULTS).forEach(function (k) { doc.setAttribute('data-' + k, prefs[k]); });
    var m = $('meta[name="theme-color"]'); if (m) m.setAttribute('content', THEME_COLOR[prefs.theme] || THEME_COLOR.sepia);
    $$('[data-pref]').forEach(function (g) {
      $$('[data-v]', g).forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs[g.getAttribute('data-pref')])); });
    });
    $$('.cb-menu button[data-v]').forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs.code)); });
    document.dispatchEvent(new CustomEvent('rl:prefs', { detail: prefs }));
  }
  function setPref(k, v) { prefs[k] = v; store.set('rl-prefs', prefs); applyPrefs(); }
  window.RLUI.setPref = setPref;

  var THEMES = [
    { v: 'light', name: 'Light', bg: '#FBFAF7', ink: '#1C1D20', acc: '#A4532A' },
    { v: 'sepia', name: 'Sepia', bg: '#F2ECE0', ink: '#2A251F', acc: '#A4532A' },
    { v: 'dark', name: 'Dark', bg: '#19181A', ink: '#ECE8E1', acc: '#EE9F72' },
    { v: 'blueprint', name: 'Blueprint', bg: '#0E2A4C', ink: '#EEF4FF', acc: '#FFD27A', fx: 'linear-gradient(rgba(150,190,255,.35) 1px, transparent 1px), linear-gradient(90deg, rgba(150,190,255,.35) 1px, transparent 1px)', fxs: '5px 5px' },
    { v: 'arcade', name: 'Arcade', bg: '#07120A', ink: '#C9F5D0', acc: '#4DFF88', fx: 'repeating-linear-gradient(0deg, rgba(0,0,0,.35) 0, rgba(0,0,0,.35) 1px, transparent 1px, transparent 3px)', fxs: 'auto' },
    { v: 'amber', name: 'Amber', bg: '#140C03', ink: '#FFE2A8', acc: '#FFB000', fx: 'repeating-linear-gradient(0deg, rgba(0,0,0,.35) 0, rgba(0,0,0,.35) 1px, transparent 1px, transparent 3px)', fxs: 'auto' },
    { v: 'felt', name: 'Felt', bg: '#0B2A21', ink: '#F0ECDC', acc: '#E3B341', fx: 'radial-gradient(circle at center, rgba(227,179,65,.55) 1px, transparent 1.4px)', fxs: '5px 5px' },
    { v: 'neon', name: 'Neon', bg: '#0D0720', ink: '#F5ECFF', acc: '#FF5FA8', fx: 'radial-gradient(40px 24px at 15% 0%, rgba(255,95,168,.55), transparent 70%), radial-gradient(40px 24px at 100% 0%, rgba(61,235,208,.4), transparent 70%)', fxs: 'auto' }
  ];
  var thBox = $('.themegrid');
  if (thBox) THEMES.forEach(function (t) {
    var b = document.createElement('button'); b.type = 'button'; b.className = 'th-opt'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v);
    b.style.setProperty('--pb', t.bg); b.style.setProperty('--pi', t.ink); b.style.setProperty('--pa', t.acc);
    if (t.fx) { b.style.setProperty('--pfx', t.fx); b.style.setProperty('--pfs', t.fxs || 'auto'); }
    b.innerHTML = '<span class="th-pv"><i></i><i></i><b></b></span><span class="th-n">' + t.name + '</span>';
    thBox.appendChild(b);
  });
  var ctBox = $('.codethemes');
  if (ctBox) CODE_THEMES.forEach(function (t) {
    var b = document.createElement('button'); b.type = 'button'; b.className = 'ct-opt'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v);
    b.style.setProperty('--ctb', t.bg); b.style.setProperty('--ctf', t.fg);
    b.style.setProperty('--ctk', t.k || 'var(--cd-k)'); b.style.setProperty('--cts', t.s || 'var(--cd-s)'); b.style.setProperty('--ctc', t.c || 'var(--cd-c)');
    b.innerHTML = '<b>def</b> step(<span>"a"</span>)<em>' + t.name + '</em>';
    ctBox.appendChild(b);
  });
  $$('[data-pref]').forEach(function (g) {
    g.addEventListener('click', function (e) {
      var b = e.target.closest('[data-v]'); if (!b || !g.contains(b)) return;
      setPref(g.getAttribute('data-pref'), b.getAttribute('data-v'));
    });
  });
  var prefsBtn = $('#prefsOpen'), prefsBox = $('#prefs');
  function openPrefs(open) {
    if (!prefsBox) return;
    prefsBox.hidden = !open; if (prefsBtn) prefsBtn.setAttribute('aria-expanded', String(open));
    if (open) paintProgress();
  }
  if (prefsBtn) prefsBtn.addEventListener('click', function (e) { e.stopPropagation(); openPrefs(prefsBox.hidden); });
  document.addEventListener('click', function (e) {
    if (prefsBox && !prefsBox.hidden && !prefsBox.contains(e.target) && !(prefsBtn && prefsBtn.contains(e.target))) openPrefs(false);
    $$('.cb-menu').forEach(function (m) { if (!m.hidden && !m.parentNode.contains(e.target)) m.hidden = true; });
  });

  // --------------------------------------------------------- navigator
  var navBtn = $('#navToggle'), scrim = $('#scrim');
  var desktop = function () { return window.innerWidth >= 1180; };
  function setNav(open, persist) {
    document.body.classList.toggle('rf-open', open);
    if (scrim) scrim.hidden = !(open && !desktop());
    if (navBtn) navBtn.setAttribute('aria-expanded', String(open));
    if (persist && desktop()) store.set('rl-rf-closed', !open);
  }
  setNav(desktop() && !store.get('rl-rf-closed', false) && !document.body.classList.contains('is-wide'), false);
  if (navBtn) navBtn.addEventListener('click', function () { setNav(!document.body.classList.contains('rf-open'), true); });
  if (scrim) scrim.addEventListener('click', function () { setNav(false, false); });
  window.addEventListener('resize', function () { if (!desktop() && document.body.classList.contains('rf-open') && scrim) scrim.hidden = false; });
  var curItem = $('.rf-item.is-here'), rfList = $('#rfList');
  if (curItem && rfList) rfList.scrollTop = Math.max(0, curItem.offsetTop - 120);
  var filter = $('#navFilter');
  if (filter) {
    filter.addEventListener('input', function () {
      var q = filter.value.trim().toLowerCase(), part = null, hit = false;
      $$('#rfList > li').forEach(function (li) {
        if (li.classList.contains('rf-part')) { if (part) part.classList.toggle('filtered-out', q !== '' && !hit); part = li; hit = false; return; }
        var ok = q === '' || li.textContent.toLowerCase().indexOf(q) !== -1;
        li.classList.toggle('filtered-out', !ok); if (ok) hit = true;
      });
      if (part) part.classList.toggle('filtered-out', q !== '' && !hit);
    });
    filter.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { var a = $('#rfList .rf-item:not(.filtered-out) a'); if (a) location.href = a.href; }
      if (e.key === 'Escape') { filter.value = ''; filter.dispatchEvent(new Event('input')); filter.blur(); }
    });
  }

  // ---------------------------------------------------- content polish
  var content = $('#content');
  var chNo = (HW.chapter && HW.n) ? String(+HW.n) : (isStep ? 'S' + HW.step : '');
  var reading = !!(HW.chapter || isStep);
  // a definition on the pathway (<dfn id="c-ID">) opens the same phrasebook card as a dotted term
  $$('dfn[id^="c-"]').forEach(function (d) { if (!d.hasAttribute('data-t')) d.setAttribute('data-t', d.id.slice(2)); });
  if (content) {
    $$('p', content).forEach(function (p) { if (/^←\s*Back to (the )?(Table of )?Contents/i.test(p.textContent.trim())) p.classList.add('backlink'); });
    $$('blockquote', content).forEach(function (q) { var s = q.querySelector('strong'); if (s && /one-sentence version|in one sentence/i.test(s.textContent)) q.classList.add('dek'); });
    $$('h2', content).forEach(function (h) {
      if (/^(Key Takeaways|Check Yourself|References|Further reading)/i.test(h.textContent.trim())) h.classList.add('h-end');
      if (/^Key Takeaways/i.test(h.textContent)) { var n = h.nextElementSibling; if (n && n.tagName === 'UL') n.classList.add('takeaways'); }
    });
    $$('table', content).forEach(function (t) {
      if (t.closest('.lab, .fig, .table-wrap')) return;
      var w = document.createElement('div'); w.className = 'table-wrap';
      var h = t.previousElementSibling; while (h && !/^H[23]$/.test(h.tagName)) h = h.previousElementSibling;
      if (h && /^References/i.test(h.textContent)) w.classList.add('refs');
      t.parentNode.insertBefore(w, t); w.appendChild(t);
    });
    $$('.plate, .wave-plate', content).forEach(function (p, i) {
      var c = p.querySelector(':scope > figcaption'); if (c) c.setAttribute('data-no', (chNo ? chNo + '.' : '') + (i + 1));
    });
    $$('h2[id], h3[id]', content).forEach(function (h) {
      var a = document.createElement('a'); a.className = 'anchor'; a.href = '#' + h.id; a.textContent = '#';
      a.setAttribute('aria-label', 'Link to this section'); h.appendChild(a);
    });
    // paragraph indexes: §section.paragraph in the margin, so any line of a reading page can be cited and linked
    if (reading) {
      var sec = 0, para = 0, stop = false;
      Array.prototype.forEach.call(content.children, function (el) {
        if (stop) return;
        if (el.tagName === 'H2') { if (el.classList.contains('h-end')) { stop = true; return; } sec++; para = 0; return; }
        if (!/^(P|UL|OL)$/.test(el.tagName) || el.classList.contains('backlink') || el.classList.contains('takeaways') || !el.textContent.trim()) return;
        para++;
        var id = 'p' + sec + '-' + para, label = sec + '.' + para;
        if (!el.id) el.id = id;
        var a = document.createElement('a'); a.className = 'pix'; a.href = '#' + el.id; a.textContent = label;
        a.title = 'Paragraph ' + label + ' — click to copy a link';
        a.addEventListener('click', function (e) {
          e.preventDefault(); history.replaceState(null, '', '#' + el.id);
          if (navigator.clipboard) navigator.clipboard.writeText(location.href).catch(function () {});
          el.classList.add('flash'); setTimeout(function () { el.classList.remove('flash'); }, 1200);
        });
        el.classList.add('has-pix'); el.insertBefore(a, el.firstChild);
      });
    }
  }

  // ------------------------------------------------------------- code
  var LANGS = { python: 'Python', py: 'Python', bash: 'Shell', sh: 'Shell', shell: 'Shell', console: 'Shell', c: 'C', cpp: 'C++', verilog: 'Verilog', systemverilog: 'SystemVerilog', sv: 'SystemVerilog', vhdl: 'VHDL', scala: 'Chisel (Scala)', tcl: 'Tcl', json: 'JSON', yaml: 'YAML', javascript: 'JavaScript', text: 'Output', plaintext: 'Text', toml: 'TOML', diff: 'Diff', make: 'Makefile' };
  $$('div.highlighter-rouge').forEach(function (b) {
    var m = (b.className.match(/language-([\w+-]+)/) || [])[1] || 'text';
    if (m === 'text' || m === 'plaintext') b.classList.add('is-output');
    var pre = b.querySelector('pre'); if (!pre) return;
    var bar = document.createElement('div'); bar.className = 'code-bar';
    var lang = document.createElement('span'); lang.className = 'cb-lang'; lang.textContent = m === 'text' ? 'Output — as printed' : (LANGS[m] || m); bar.appendChild(lang);
    if (m !== 'text' && m !== 'plaintext') {
      var tb = document.createElement('button'); tb.type = 'button'; tb.className = 'cb-btn cb-theme'; tb.setAttribute('aria-haspopup', 'true');
      tb.innerHTML = '<span class="cb-dot" aria-hidden="true"></span>theme';
      var menu = document.createElement('div'); menu.className = 'cb-menu'; menu.hidden = true; menu.setAttribute('role', 'menu');
      CODE_THEMES.forEach(function (t) {
        var o = document.createElement('button'); o.type = 'button'; o.setAttribute('role', 'menuitemradio'); o.setAttribute('data-v', t.v);
        o.innerHTML = '<span class="sw" style="background:' + (t.v === 'auto' ? 'var(--cd-bg)' : t.bg) + '"></span>' + t.name;
        o.addEventListener('click', function () { setPref('code', t.v); menu.hidden = true; });
        menu.appendChild(o);
      });
      tb.addEventListener('click', function (e) { e.stopPropagation(); $$('.cb-menu').forEach(function (x) { if (x !== menu) x.hidden = true; }); menu.hidden = !menu.hidden; });
      bar.appendChild(tb); b.appendChild(menu);
    }
    var cp = document.createElement('button'); cp.type = 'button'; cp.className = 'cb-btn'; cp.textContent = 'copy';
    cp.addEventListener('click', function () {
      var txt = pre.innerText.replace(/\n$/, '');
      var ok = function () { cp.textContent = 'copied'; cp.classList.add('ok'); setTimeout(function () { cp.textContent = 'copy'; cp.classList.remove('ok'); }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(ok, function () {}); else ok();
    });
    bar.appendChild(cp);
    b.insertBefore(bar, b.firstChild);
  });
  applyPrefs();

  // ------------------------------------------------ phrasebook popovers
  var pop = $('#termPop'), PB = null, PB_STEPS = {}, popFor = null;
  function loadPB(cb) {
    if (PB) return cb();
    fetch(HW.base + '/assets/data/phrasebook.json').then(function (r) { return r.json(); }).then(function (d) {
      PB = {}; (d.terms || []).forEach(function (t) { PB[t.id] = t; }); PB_STEPS = d.steps || {}; cb();
    }).catch(function () { PB = {}; cb(); });
  }
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function showTerm(el) {
    loadPB(function () {
      var t = PB[el.getAttribute('data-t')];
      if (!t || !pop) return;
      var st = PB_STEPS[t.id], links = [];
      if (st && st[1] !== HW.step) links.push('<a href="' + HW.base + '/' + st[0] + '.html#c-' + esc(t.id) + '">First met: pathway step ' + st[1] + ' →</a>');
      else if (st) links.push('<span class="pp-here">Introduced on this step</span>');
      if (t.ch && /^\d\d_/.test(t.ch)) links.push('<a href="' + HW.base + '/' + t.ch + '.html">Chapter ' + (+t.ch.slice(0, 2)) + ' →</a>');
      links.push('<a href="' + HW.base + '/phrasebook.html#' + esc(t.id) + '">Phrasebook</a>');
      var WN = { core: 'shared foundation', act: 'robots & agents', train: 'training models' };
      pop.innerHTML = '<div class="pp-t">' + esc(t.term) + '<span class="pp-c">' + esc(t.cat) + '</span></div>' +
        (t.w ? '<span class="wtag w-' + esc(t.w) + '">' + esc(WN[t.w] || t.w) + '</span>' : '') +
        '<p class="pp-m">' + esc(t.means) + '</p>' + (t.ml ? '<p class="pp-ml"><b>ML brain</b>' + esc(t.ml) + '</p>' : '') +
        '<div class="pp-links">' + links.join('') + '</div>';
      pop.hidden = false;
      var r = el.getBoundingClientRect(), pw = pop.offsetWidth, ph = pop.offsetHeight;
      var x = Math.max(8, Math.min(window.innerWidth - pw - 8, r.left + r.width / 2 - pw / 2));
      var y = r.bottom + 8; if (y + ph > window.innerHeight - 8) y = r.top - ph - 8;
      pop.style.left = (x + window.scrollX) + 'px'; pop.style.top = (y + window.scrollY) + 'px';
      popFor = el;
      $$('[data-t].on').forEach(function (x) { x.classList.remove('on'); }); el.classList.add('on');
      if (el.closest('.overheard')) { el.classList.add('seen'); paintOverheard(el.closest('.overheard')); }
    });
  }
  function hideTerm() { if (pop) pop.hidden = true; if (popFor) popFor.classList.remove('on'); popFor = null; }
  $$('[data-t]').forEach(function (el) {
    if (el.closest('.pb-e')) return;
    el.setAttribute('tabindex', '0'); el.setAttribute('role', 'button');
    el.addEventListener('click', function (e) { e.stopPropagation(); if (popFor === el) hideTerm(); else showTerm(el); });
    el.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showTerm(el); } });
  });
  document.addEventListener('click', function (e) { if (pop && !pop.hidden && !pop.contains(e.target)) hideTerm(); });
  window.addEventListener('resize', hideTerm);
  function paintOverheard(box) {
    var all = $$('[data-t]', box), seen = all.filter(function (x) { return x.classList.contains('seen'); }).length;
    var tip = $('.oh-tip', box); if (tip) tip.textContent = seen >= all.length ? 'Decoded all ' + all.length + ' terms. You can follow this conversation now.' : 'Tap the dotted words to decode them · ' + seen + ' of ' + all.length + ' decoded';
  }
  $$('.overheard').forEach(function (box) {
    if (!$('.oh-tip', box)) { var t = document.createElement('span'); t.className = 'oh-tip'; box.appendChild(t); }
    paintOverheard(box);
  });
  window.RLUI.showTerm = showTerm;

  // ------------------------------------------------ phrasebook filter
  var pbList = $('#pbList'), pbQ = $('#pbQ'), pbCount = $('#pbCount'), pbCat = 'all', pbW = 'all';
  function pbFilter() {
    if (!pbList) return;
    var q = (pbQ ? pbQ.value : '').trim().toLowerCase(), n = 0;
    $$('.pb-e', pbList).forEach(function (e) {
      var ok = (pbCat === 'all' || e.getAttribute('data-cat') === pbCat) && (pbW === 'all' || e.getAttribute('data-w') === pbW) && (!q || e.textContent.toLowerCase().indexOf(q) !== -1);
      e.hidden = !ok; if (ok) n++;
    });
    if (pbCount) pbCount.textContent = n + ' term' + (n === 1 ? '' : 's');
  }
  if (pbList) {
    if (pbQ) pbQ.addEventListener('input', pbFilter);
    $$('.pb-worlds button').forEach(function (b) {
      b.addEventListener('click', function () {
        pbW = b.getAttribute('data-w');
        $$('.pb-worlds button').forEach(function (x) { x.classList.toggle('on', x === b); });
        pbFilter();
      });
    });
    $$('.pb-cats button').forEach(function (b) {
      b.addEventListener('click', function () {
        pbCat = b.getAttribute('data-cat');
        $$('.pb-cats button').forEach(function (x) { x.classList.toggle('on', x === b); });
        pbFilter();
      });
    });
    if (location.hash) { var tgt = document.getElementById(location.hash.slice(1)); if (tgt) setTimeout(function () { tgt.scrollIntoView({ block: 'center' }); }, 50); }
    pbFilter();
  }

  // ------------------------------------------------- reading progress
  var prog = store.get('rl-progress', {});
  function level(p) { var r = prog[p]; if (!r) return 0; if (r.done) return 4; return r.n ? Math.min(3, Math.floor(4 * (r.s || []).length / r.n)) : 0; }
  function paintProgress() {
    $$('.st-trace a[data-path]').forEach(function (a) { a.classList.toggle('read', level(norm(a.getAttribute('data-path'))) === 4); });
    $$('.rf-item a[data-path], .cpart a[data-path], a.rt-step[data-path]').forEach(function (a) {
      var p = norm(a.getAttribute('data-path')), lv = level(p);
      var li = a.closest('.rf-item'); if (li) li.classList.toggle('is-read', lv === 4);
      a.classList.toggle('is-read', lv === 4);
      $$('.rf-meter i', a).forEach(function (c, j) { c.classList.toggle('on', j < lv); });
    });
    var isDone = function (p) { return level(p) === 4; };
    var sDone = stepPaths.filter(isDone).length, cDone = chapterPaths.filter(isDone).length;
    var done = sDone + cDone, total = stepPaths.length + chapterPaths.length;
    ['#rfWord', '#pfWord'].forEach(function (sel) {
      var w = $(sel); if (!w) return; w.innerHTML = '';
      [stepPaths, chapterPaths].forEach(function (list, g) {
        var row = document.createElement('span'); row.className = g ? 'lw-ch' : 'lw-st';
        list.forEach(function (p) { var i = document.createElement('i'); var lv = level(p); if (lv === 4) i.className = 'on'; else if (lv > 0) i.className = 'part'; i.title = p.replace('/', ''); row.appendChild(i); });
        w.appendChild(row);
      });
    });
    var rc = $('#rfCount'); if (rc) rc.textContent = 'pathway ' + sDone + '/' + stepPaths.length + ' · guide ' + cDone + '/' + chapterPaths.length;
    var pc = $('#pfCount'); if (pc) pc.textContent = sDone + ' of ' + stepPaths.length + ' pathway steps · ' + cDone + ' of ' + chapterPaths.length + ' chapters' + (done === total && total ? ' · converged!' : '');
    var mr = $('#markRead'); if (mr) { var d = level(here) === 4, what = mr.getAttribute('data-what') || 'chapter'; mr.setAttribute('aria-pressed', String(d)); $('.mr-t', mr).textContent = d ? 'Read — mark as unread' : 'Mark ' + what + ' as read'; }
    document.dispatchEvent(new CustomEvent('rl:progress', { detail: { done: done, total: total } }));
  }
  window.RLUI.level = level; window.RLUI.norm = norm;
  function wireReset(btn) {
    if (!btn) return;
    var armed = null, label = btn.textContent;
    btn.addEventListener('click', function (e) {
      e.stopPropagation();
      if (!armed) {
        btn.classList.add('confirm'); btn.textContent = 'Click again to clear';
        armed = setTimeout(function () { btn.classList.remove('confirm'); btn.textContent = label; armed = null; }, 3200);
        return;
      }
      clearTimeout(armed); armed = null; btn.classList.remove('confirm'); btn.textContent = 'Cleared';
      prog = {}; store.del('rl-progress'); seen = {}; paintToc(); paintProgress();
      setTimeout(function () { btn.textContent = label; }, 1400);
    });
  }
  wireReset($('#rfReset')); wireReset($('#pfReset'));
  var mr = $('#markRead');
  if (mr) mr.addEventListener('click', function () {
    var r = prog[here] || { s: [], n: 0 };
    r.done = r.done ? null : Date.now();
    prog[here] = r; store.set('rl-progress', prog); paintProgress();
  });

  var h2s = (content && (HW.chapter || isStep)) ? $$('h2[id]', content).filter(function (h) { return !h.classList.contains('h-end'); }) : [];
  var toc = $('#rfToc'), seen = {};
  if (prog[here] && prog[here].s) prog[here].s.forEach(function (id) { seen[id] = true; });
  if (toc && h2s.length) h2s.forEach(function (h) {
    var li = document.createElement('li'), a = document.createElement('a');
    a.href = '#' + h.id; a.setAttribute('data-sec', h.id); a.textContent = h.textContent.replace(/#$/, '').trim();
    li.appendChild(a); toc.appendChild(li);
  });
  function paintToc() { $$('#rfToc a').forEach(function (a) { a.classList.toggle('seen', !!seen[a.getAttribute('data-sec')]); }); }
  paintToc();

  // the learning curve: a noisy return that climbs from left to right; the part you have read is lit
  var rp = $('#retprog'), rpOn = null, RPW = 1600;
  if (rp) {
    var seed = 7, rnd = function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    var pts = [], N = 160, x, yv;
    for (var c = 0; c <= N; c++) {
      x = c / N; yv = 1 - Math.exp(-4.2 * x);                       // a learning curve: fast, then slower
      yv = yv * 0.86 + 0.07 + (rnd() - 0.5) * 0.16 * (1 - 0.6 * x); // with seed noise that shrinks as it converges
      pts.push([x * RPW, 7.4 - Math.max(0, Math.min(1, yv)) * 6.8]);
    }
    var d = 'M' + pts.map(function (q) { return q[0].toFixed(1) + ' ' + q[1].toFixed(2); }).join(' L');
    rp.innerHTML = '<svg viewBox="0 0 ' + RPW + ' 8" preserveAspectRatio="none"><defs><clipPath id="rpclip"><rect id="rprect" x="0" y="0" width="0" height="8"/></clipPath></defs><path class="rp-area" d="' + d + ' L' + RPW + ' 8 L0 8 Z" clip-path="url(#rpclip)"/><path class="rp-base" d="' + d + '"/><path class="rp-on" d="' + d + '" clip-path="url(#rpclip)"/></svg>';
    rpOn = $('#rprect', rp);
  }
  var ticking = false;
  function onScroll() {
    ticking = false;
    var y = window.scrollY, vh = window.innerHeight;
    if (rpOn && content) {
      var top = content.offsetTop, h = content.offsetHeight - vh * .6;
      var f = h > 0 ? Math.max(0, Math.min(1, (y - top + vh * .4) / h)) : 1;
      rpOn.setAttribute('width', String(Math.round(f * RPW)));
    }
    if (!h2s.length) return;
    var endY = content.offsetTop + content.offsetHeight, changed = false, cur = null;
    h2s.forEach(function (h, i) {
      var t = h.getBoundingClientRect().top + y;
      var b = i + 1 < h2s.length ? h2s[i + 1].getBoundingClientRect().top + y : endY;
      if (t < y + vh * .35) cur = h.id;
      if (!seen[h.id] && b < y + vh * .92 && t < y + vh * .6) { seen[h.id] = true; changed = true; }
    });
    $$('#rfToc a').forEach(function (a) { a.classList.toggle('cur', a.getAttribute('data-sec') === cur); });
    if (changed) {
      var r = prog[here] || { s: [], n: h2s.length };
      r.s = Object.keys(seen); r.n = h2s.length;
      if (!r.done && r.s.length >= r.n) r.done = Date.now();
      prog[here] = r; store.set('rl-progress', prog); paintToc(); paintProgress();
    }
  }
  window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  window.addEventListener('load', onScroll);
  paintProgress(); onScroll();

  // ------------------------------------------------------------ search
  var pal = $('#palette'), palIn = $('#palInput'), palRes = $('#palResults'), idx = null, sel = 0, hits = [];
  function loadIndex(cb) {
    if (idx) return cb();
    fetch(HW.base + '/assets/data/search.json').then(function (r) { return r.json(); }).then(function (d) { idx = d; cb(); }).catch(function () { idx = []; cb(); });
  }
  function score(item, q) {
    var t = (item.t || '').toLowerCase(), s = ((item.s || '') + ' ' + (item.k || '')).toLowerCase(), terms = q.split(/\s+/).filter(Boolean), sc = 0;
    for (var i = 0; i < terms.length; i++) {
      var w = terms[i], ti = t.indexOf(w), si = s.indexOf(w);
      if (ti === 0) sc += 6; else if (ti > 0) sc += (/[\s(\-/]/.test(t[ti - 1]) ? 4.5 : 3);
      else if (si !== -1) sc += 1.4; else return 0;
    }
    if (item.kind === 'term') sc += .7; if (item.kind === 'page') sc += .8;
    return sc;
  }
  function render(q) {
    q = q.trim().toLowerCase(); palRes.innerHTML = '';
    if (!q) hits = idx.filter(function (i) { return i.kind === 'page'; }).slice(0, 30);
    else hits = idx.map(function (i) { return { i: i, s: score(i, q) }; }).filter(function (x) { return x.s > 0; }).sort(function (a, b) { return b.s - a.s; }).slice(0, 40).map(function (x) { return x.i; });
    if (!hits.length) { palRes.innerHTML = '<li class="pal-empty">No match. Try a term from a paper or a meeting: “advantage”, “replay buffer”, “KL penalty”.</li>'; return; }
    var K = { page: 'page', sec: 'section', term: 'phrasebook', lab: 'lab' };
    hits.forEach(function (h, i) {
      var li = document.createElement('li'); if (i === sel) li.className = 'on';
      var a = document.createElement('a'); a.href = HW.base + h.u;
      a.innerHTML = '<span class="pr-k">' + (K[h.kind] || h.kind) + '</span><span><span class="pr-t"></span><span class="pr-s"></span></span><span class="pr-n"></span>';
      a.querySelector('.pr-t').textContent = h.t; a.querySelector('.pr-s').textContent = h.s || ''; a.querySelector('.pr-n').textContent = h.n || '';
      li.appendChild(a); palRes.appendChild(li);
    });
  }
  function openPal() { if (!pal) return; pal.hidden = false; palIn.value = ''; sel = 0; loadIndex(function () { render(''); }); setTimeout(function () { palIn.focus(); }, 10); }
  function closePal() { if (pal) pal.hidden = true; }
  window.RLUI.openSearch = openPal;
  var sb = $('#searchOpen'); if (sb) sb.addEventListener('click', openPal);
  if (pal) pal.addEventListener('click', function (e) { if (e.target === pal) closePal(); });
  if (palIn) palIn.addEventListener('input', function () { sel = 0; render(palIn.value); });
  if (palIn) palIn.addEventListener('keydown', function (e) {
    var lis = $$('li', palRes);
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = Math.min(lis.length - 1, sel + 1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(0, sel - 1); }
    else if (e.key === 'Enter') { var a = lis[sel] && lis[sel].querySelector('a'); if (a) location.href = a.href; return; }
    else return;
    lis.forEach(function (l, i) { l.classList.toggle('on', i === sel); }); if (lis[sel]) lis[sel].scrollIntoView({ block: 'nearest' });
  });
  document.addEventListener('keydown', function (e) {
    var tag = (e.target.tagName || '').toLowerCase(), typing = tag === 'input' || tag === 'textarea' || tag === 'select' || e.target.isContentEditable;
    if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing)) { e.preventDefault(); openPal(); }
    if (e.key === 'Escape') { closePal(); openPrefs(false); hideTerm(); if (!desktop()) setNav(false, false); }
  });
})();
