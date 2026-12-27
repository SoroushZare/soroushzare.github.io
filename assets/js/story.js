/* Research story: one set of lines carried through the loop as the reader scrolls.
   Sense (live EEG) -> Decode (class probability) -> Control (step response) -> Assist (elbow).
   Built from the existing .loop cards; without room or with reduced motion the 2x2 grid stays. */
(function () {
  'use strict';
  var list = document.querySelector('#research .loop');
  if (!list || !window.requestAnimationFrame) return;

  var wide = matchMedia('(min-width: 900px)');
  var still = matchMedia('(prefers-reduced-motion: reduce)');
  var W = 520, H = 320, N = 220, K = 6, X0 = 70, X1 = 500;
  var built = null;

  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function ease(u) { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); }
  function sig(v) { return 1 / (1 + Math.exp(-v)); }
  function xs(i) { return X0 + (X1 - X0) * i / (N - 1); }

  // Deterministic "EEG": a few incommensurate sines per channel, drifting with time.
  var F = [];
  for (var k = 0; k < K; k++) F.push([0.031 + k * 0.0041, 0.073 - k * 0.0037, 0.151 + k * 0.006, k * 1.7]);
  function eeg(x, t, k) {
    var f = F[k];
    return Math.sin(x * f[0] + t * 1.9 + f[3]) * 0.5 + Math.sin(x * f[1] - t * 2.6 + f[3] * 2) * 0.3 + Math.sin(x * f[2] + t * 4.1) * 0.14 + Math.sin(x * (0.37 + k * 0.013) - t * 7.3 + k) * 0.07;
  }

  // Each scene returns K polylines of N points in a W x H box.
  function sense(t) {
    var L = [];
    for (var k = 0; k < K; k++) {
      var row = 46 + k * 44, pts = [];
      for (var i = 0; i < N; i++) {
        var x = xs(i), inWin = ease((x - 292) / 22) * ease((418 - x) / 22), damp = k < 3 ? 1 - 0.68 * inWin : 1;
        pts.push([x, row + 13 * damp * eeg(x, t, k)]);
      }
      L.push(pts);
    }
    return L;
  }
  function py(p) { return 262 - p * 214; }
  function decode(t) {
    var R = [], S = [], Lf = [], T = [];
    for (var i = 0; i < N; i++) {
      var x = X0 + (xs(i) - X0) * 0.86, s = sig((x - 260) / 34), w = 0.012 * Math.sin(x * 0.21 + t * 2);
      R.push([x, py(0.33 + 0.55 * s + w)]);
      S.push([x, py(0.33 - 0.17 * s - w * 0.7)]);
      Lf.push([x, py(0.33 - 0.25 * s + w * 0.6)]);
      T.push([x, py(0.7)]);
    }
    return [R, S, Lf, T, S, Lf];
  }
  function control() {
    var R = [], T = [];
    for (var i = 0; i < N; i++) {
      var x = xs(i), y = 250;
      if (x >= 130) { var s = (x - 130) / 370 * 11; y = 250 - 140 * (1 - Math.exp(-0.55 * s) * (Math.cos(2.1 * s) + 0.26 * Math.sin(2.1 * s))); }
      R.push([x, y]);
      T.push([x, x < 130 ? 250 : 110]);
    }
    return [R, T, T, T, T, T];
  }
  var EL = [258, 246];
  function seg(a, b) { var p = []; for (var i = 0; i < N; i++) { var u = i / (N - 1); p.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]); } return p; }
  function fore(deg) { var r = deg * Math.PI / 180; return seg(EL, [EL[0] + 210 * Math.cos(r), EL[1] - 210 * Math.sin(r)]); }
  function assist() { return [fore(62), seg([168, 62], EL), fore(12), fore(25), fore(38), fore(50)]; }

  // Per scene, per line: width, alpha, colour key.
  var STY = [
    [[1.7, 1, 'a'], [1.7, 1, 'a'], [1.7, 1, 'a'], [1.1, 0.9, 'm'], [1.1, 0.9, 'm'], [1.1, 0.9, 'm']],
    [[2, 1, 'a'], [1.2, 0.9, 'm'], [1.2, 0.9, 'm'], [1, 0.8, 'm'], [1.2, 0.9, 'm'], [1.2, 0.9, 'm']],
    [[2, 1, 'a'], [1.1, 0.85, 'm'], [1.1, 0.85, 'm'], [1.1, 0.85, 'm'], [1.1, 0.85, 'm'], [1.1, 0.85, 'm']],
    [[7, 1, 'a'], [7, 1, 'i'], [7, 0.13, 'a'], [7, 0.13, 'a'], [7, 0.13, 'a'], [7, 0.13, 'a']]
  ];
  var SCENES = [sense, decode, control, assist];

  function rgb(c) {
    var d = document.createElement('div'); d.style.color = c; document.body.appendChild(d);
    var m = getComputedStyle(d).color.match(/\d+(\.\d+)?/g).map(Number); d.remove(); return m;
  }
  var pal = {};
  function palette() {
    var cs = getComputedStyle(document.documentElement);
    pal = { a: rgb(cs.getPropertyValue('--accent')), m: rgb(cs.getPropertyValue('--ink-3')), i: rgb(cs.getPropertyValue('--ink-2')),
            line: cs.getPropertyValue('--line').trim(), soft: cs.getPropertyValue('--accent-soft').trim(), surface: cs.getPropertyValue('--surface').trim(),
            mono: cs.getPropertyValue('--mono').trim() };
  }
  function mix(a, b, u) { return 'rgb(' + a.map(function (v, j) { return Math.round(v + (b[j] - v) * u); }).join(',') + ')'; }

  function build() {
    var items = [].slice.call(list.children);
    var story = document.createElement('div'); story.className = 'story';
    var stick = document.createElement('div'); stick.className = 'story__sticky';
    var stage = document.createElement('div'); stage.className = 'story__stage';
    var cv = document.createElement('canvas'); cv.className = 'story__canvas';
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Schematic: EEG traces become a decoded class probability, then a controller response, then an assisted elbow movement. Plots are schematic, not measured data.');
    stage.appendChild(cv);
    var rail = document.createElement('div'); rail.className = 'story__rail'; rail.innerHTML = '<span></span>';
    var steps = document.createElement('ol'); steps.className = 'story__steps';
    items.forEach(function (li) {
      var s = document.createElement('li');
      [].slice.call(li.children).forEach(function (c) { if (!c.classList.contains('loop__plot')) s.appendChild(c.cloneNode(true)); });
      steps.appendChild(s);
    });
    var side = document.createElement('div'); side.className = 'story__side';
    side.appendChild(rail); side.appendChild(steps);
    stick.appendChild(stage); stick.appendChild(side);
    story.appendChild(stick);
    var body = list.closest('.section__body');
    body.parentNode.insertBefore(story, body.nextSibling);
    return { story: story, cv: cv, ctx: cv.getContext('2d'), steps: [].slice.call(steps.children), bar: rail.firstChild, t: 0, last: 0, raf: 0, visible: false };
  }

  function progress() {
    var r = built.story.getBoundingClientRect(), sh = built.story.firstChild.offsetHeight;
    return clamp(-r.top / Math.max(1, r.height - sh), 0, 1);
  }

  function size() {
    var c = built.cv, dpr = Math.min(2, window.devicePixelRatio || 1), w = c.clientWidth || W;
    c.width = Math.round(w * dpr); c.height = Math.round(w * H / W * dpr);
    built.scale = c.width / W;
  }

  function text(ctx, s, x, y, a, col, align) {
    if (a <= 0.01) return;
    ctx.globalAlpha = a; ctx.fillStyle = col; ctx.textAlign = align || 'left'; ctx.fillText(s, x, y);
  }

  function draw() {
    var ctx = built.ctx, p = progress(), f = p * 3, i = Math.min(2, Math.floor(f)), u = ease((f - i - 0.3) / 0.55);
    if (p >= 1) { i = 2; u = 1; }
    var t = built.t, A = SCENES[i](t), B = SCENES[i + 1](t), sa = STY[i], sb = STY[i + 1];
    var near = function (k) { return clamp(1 - Math.abs(f - k) * 2.2, 0, 1); };
    ctx.setTransform(built.scale, 0, 0, built.scale, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.font = '400 11px ' + (pal.mono || 'monospace');

    // Scene furniture, faded in near its scene.
    var n0 = near(0), n1 = near(1), n2 = near(2), n3 = near(3);
    if (n0 > 0) { ctx.globalAlpha = n0; ctx.fillStyle = pal.soft; ctx.fillRect(300, 22, 110, 270); }
    var ax = Math.max(n1, n2);
    if (ax > 0) {
      ctx.globalAlpha = ax; ctx.strokeStyle = pal.line; ctx.lineWidth = 1;
      ctx.beginPath(); [48, 155, 262].forEach(function (y) { ctx.moveTo(X0, y); ctx.lineTo(X1, y); }); ctx.stroke();
      ctx.strokeStyle = mix(pal.i, pal.i, 0); ctx.beginPath(); ctx.moveTo(X0, 36); ctx.lineTo(X0, 262); ctx.lineTo(X1, 262); ctx.stroke();
    }
    if (n3 > 0) {
      ctx.globalAlpha = n3; ctx.strokeStyle = mix(pal.m, pal.m, 0); ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(EL[0], EL[1]); ctx.lineTo(486, EL[1]); ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = mix(pal.a, pal.a, 0); ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(EL[0], EL[1], 92, 0, -62 * Math.PI / 180, true); ctx.stroke();
    }

    // The carried lines.
    for (var k = 0; k < K; k++) {
      var w = sa[k][0] + (sb[k][0] - sa[k][0]) * u, al = sa[k][1] + (sb[k][1] - sa[k][1]) * u;
      ctx.globalAlpha = al; ctx.lineWidth = w; ctx.strokeStyle = mix(pal[sa[k][2]], pal[sb[k][2]], u);
      if (i === 0 && k === 3 && u > 0.6 || i === 1 && k === 3 && u < 0.4) ctx.setLineDash([4, 4]); else ctx.setLineDash([]);
      ctx.beginPath();
      for (var j = 0; j < N; j++) {
        var x = A[k][j][0] + (B[k][j][0] - A[k][j][0]) * u, y = A[k][j][1] + (B[k][j][1] - A[k][j][1]) * u;
        if (j) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    if (n3 > 0) { // joints
      ctx.globalAlpha = n3; ctx.fillStyle = pal.surface; ctx.strokeStyle = mix(pal.i, pal.i, 0); ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(EL[0], EL[1], 9, 0, 7); ctx.fill(); ctx.stroke();
    }

    // Labels.
    var mc = mix(pal.m, pal.m, 0), ac = mix(pal.a, pal.a, 0);
    ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4'].forEach(function (s, k) { text(ctx, s, X0 - 12, 50 + k * 44, n0, k < 3 ? ac : mc, 'right'); });
    text(ctx, 'imagery', 355, 308, n0, ac, 'center');
    text(ctx, 'right', 448, py(0.88) + 4, n1, ac); text(ctx, 'rest', 448, py(0.16) + 4, n1, mc); text(ctx, 'left', 448, py(0.08) + 6, n1, mc);
    text(ctx, 'threshold', X0 + 6, py(0.7) - 7, n1, mc); text(ctx, 'class probability', X0, 282, n1, mc); text(ctx, 'time', X1, 282, Math.max(n1, n2), mc, 'right');
    text(ctx, 'target', X1, 100, n2, mc, 'right'); text(ctx, 'response', X1, 132, n2, ac, 'right'); text(ctx, 'joint command', X0, 282, n2, mc);
    text(ctx, 'elbow', EL[0] - 22, EL[1] + 30, n3, mc, 'right'); text(ctx, 'rest', 486, EL[1] + 22, n3, mc, 'right'); text(ctx, '\u03b8 assisted', EL[0] + 104, EL[1] - 46, n3, ac);
    ctx.globalAlpha = 1;

    var active = Math.round(f);
    built.steps.forEach(function (s, k) { s.classList.toggle('is-active', k === active); s.classList.toggle('is-past', k < active); });
    built.bar.style.transform = 'scaleY(' + p + ')';
  }

  function loop(now) {
    built.raf = 0;
    if (!built.visible || !built.on) return;
    if (built.last) built.t += Math.min(0.05, (now - built.last) / 1000);
    built.last = now;
    draw();
    built.raf = requestAnimationFrame(loop);
  }
  function kick() { if (built && built.visible && !built.raf && !document.hidden) { built.last = 0; built.raf = requestAnimationFrame(loop); } }

  function enable() {
    if (!built) {
      built = build();
      new IntersectionObserver(function (e) { built.visible = e[0].isIntersecting; kick(); }).observe(built.story);
      window.addEventListener('resize', function () { if (built.on) { size(); draw(); } });
      document.addEventListener('visibilitychange', kick);
      new MutationObserver(function () { palette(); if (built.on) draw(); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { palette(); if (built.on) draw(); });
    }
    built.on = true;
    document.documentElement.classList.add('has-story');
    palette(); size(); draw(); kick();
  }
  function disable() {
    if (!built) return;
    built.on = false; built.visible = false;
    document.documentElement.classList.remove('has-story');
  }
  function decide() { if (wide.matches && !still.matches) enable(); else disable(); }
  [wide, still].forEach(function (m) { if (m.addEventListener) m.addEventListener('change', decide); });
  decide();
})();
