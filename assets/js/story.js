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
  function ang(t) { return 56 + 8 * Math.sin(t * 1.3); }
  function assist(t) { var g = ang(t); return [fore(g), seg([168, 62], EL), fore(g * 0.2), fore(g * 0.4), fore(g * 0.6), fore(g * 0.8)]; }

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
  function rgba(c, a) { return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')'; }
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
    if (built.done) return 1;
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
    var ctx = built.ctx, p = progress(), f = p * 3, i = Math.min(2, Math.floor(f)), u = ease((f - i - 0.18) / 0.5);
    if (p >= 1) { i = 2; u = 1; }
    var t = built.t, A = SCENES[i](t), B = SCENES[i + 1](t), sa = STY[i], sb = STY[i + 1];
    var near = function (k) { return clamp(1 - Math.abs(f - k) * 2.2, 0, 1); };
    var n0 = near(0), n1 = near(1), n2 = near(2), n3 = near(3), sig3 = 1 - n3;
    var P = [];
    for (var k = 0; k < K; k++) {
      var L = [];
      for (var j = 0; j < N; j++) L.push([A[k][j][0] + (B[k][j][0] - A[k][j][0]) * u, A[k][j][1] + (B[k][j][1] - A[k][j][1]) * u]);
      P.push(L);
    }
    var ac = mix(pal.a, pal.a, 0), mc = mix(pal.m, pal.m, 0), ic = mix(pal.i, pal.i, 0);
    ctx.setTransform(built.scale, 0, 0, built.scale, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.font = '400 11px ' + (pal.mono || 'monospace');
    function path(L, from, to) { ctx.beginPath(); for (var j = from; j <= to; j++) { if (j === from) ctx.moveTo(L[j][0], L[j][1]); else ctx.lineTo(L[j][0], L[j][1]); } }

    // Furniture.
    if (n0 > 0) {
      ctx.globalAlpha = n0; ctx.fillStyle = pal.soft; ctx.fillRect(292, 22, 126, 270);
      var sx = X0 + ((t * 70) % (X1 - X0));                       // oscilloscope sweep
      var g0 = ctx.createLinearGradient(sx - 60, 0, sx, 0); g0.addColorStop(0, rgba(pal.a, 0)); g0.addColorStop(1, rgba(pal.a, 0.10));
      ctx.fillStyle = g0; ctx.fillRect(sx - 60, 22, 60, 270);
      ctx.globalAlpha = n0 * 0.5; ctx.strokeStyle = ac; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sx, 22); ctx.lineTo(sx, 292); ctx.stroke();
    }
    var ax = Math.max(n1, n2);
    if (ax > 0) {
      ctx.globalAlpha = ax; ctx.strokeStyle = pal.line; ctx.lineWidth = 1;
      ctx.beginPath(); [48, 155, 262].forEach(function (y) { ctx.moveTo(X0, y); ctx.lineTo(X1, y); }); ctx.stroke();
      ctx.strokeStyle = ic; ctx.beginPath(); ctx.moveTo(X0, 36); ctx.lineTo(X0, 262); ctx.lineTo(X1, 262); ctx.stroke();
    }
    if (n1 > 0) {                                                   // confidence area under the winning class
      var g1 = ctx.createLinearGradient(0, 60, 0, 262); g1.addColorStop(0, rgba(pal.a, 0.22)); g1.addColorStop(1, rgba(pal.a, 0));
      ctx.globalAlpha = n1; ctx.fillStyle = g1; path(P[0], 0, N - 1); ctx.lineTo(P[0][N - 1][0], 262); ctx.lineTo(P[0][0][0], 262); ctx.closePath(); ctx.fill();
    }
    if (n2 > 0) {                                                   // tracking error
      ctx.globalAlpha = n2 * 0.9; ctx.fillStyle = pal.soft; path(P[0], 0, N - 1);
      for (var j2 = N - 1; j2 >= 0; j2--) ctx.lineTo(P[1][j2][0], P[1][j2][1]); ctx.closePath(); ctx.fill();
    }
    var th = ang(t);
    if (n3 > 0) {
      ctx.globalAlpha = n3; ctx.strokeStyle = mc; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(EL[0], EL[1]); ctx.lineTo(486, EL[1]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = rgba(pal.a, 0.10); ctx.beginPath(); ctx.moveTo(EL[0], EL[1]); ctx.arc(EL[0], EL[1], 92, 0, -th * Math.PI / 180, true); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = ac; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(EL[0], EL[1], 92, 0, -th * Math.PI / 180, true); ctx.stroke();
    }

    // The carried lines.
    for (var k2 = 0; k2 < K; k2++) {
      var w = sa[k2][0] + (sb[k2][0] - sa[k2][0]) * u, al = sa[k2][1] + (sb[k2][1] - sa[k2][1]) * u;
      var col = mix(pal[sa[k2][2]], pal[sb[k2][2]], u);
      ctx.globalAlpha = al; ctx.lineWidth = w;
      var isA = sa[k2][2] === 'a' && sb[k2][2] === 'a' && al > 0.5 && sig3 > 0.5;
      if (isA) { var gl = ctx.createLinearGradient(X0, 0, X1, 0); gl.addColorStop(0, rgba(pal.a, 0.35)); gl.addColorStop(0.55, col); gl.addColorStop(1, col); ctx.strokeStyle = gl; }
      else ctx.strokeStyle = col;
      if (i === 0 && k2 === 3 && u > 0.6 || i === 1 && k2 === 3 && u < 0.4) ctx.setLineDash([4, 4]); else ctx.setLineDash([]);
      path(P[k2], 0, N - 1); ctx.stroke();
    }
    ctx.setLineDash([]);

    // A pulse travelling along each accent signal.
    var heads = n0 > 0.3 ? [0, 1, 2] : [0];
    if (sig3 > 0.05) heads.forEach(function (k3) {
      var ph = (t * 0.32 + k3 * 0.21) % 1, jh = Math.floor(ph * (N - 1)), j0 = Math.max(0, jh - 22);
      var pt = P[k3][jh], fade = sig3 * clamp(Math.min(ph, 1 - ph) * 12, 0, 1);
      ctx.globalAlpha = 0.55 * fade; ctx.strokeStyle = ac; ctx.lineWidth = 3.2; path(P[k3], j0, jh); ctx.stroke();
      ctx.globalAlpha = 0.18 * fade; ctx.fillStyle = ac; ctx.beginPath(); ctx.arc(pt[0], pt[1], 9, 0, 7); ctx.fill();
      ctx.globalAlpha = fade; ctx.beginPath(); ctx.arc(pt[0], pt[1], 3.2, 0, 7); ctx.fill();
    });
    if (n3 > 0) {                                                   // joint and hand
      var hand = P[0][N - 1];
      ctx.globalAlpha = n3 * 0.2; ctx.fillStyle = ac; ctx.beginPath(); ctx.arc(hand[0], hand[1], 14 + 2 * Math.sin(t * 3), 0, 7); ctx.fill();
      ctx.globalAlpha = n3; ctx.fillStyle = pal.surface; ctx.strokeStyle = ac; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(hand[0], hand[1], 6, 0, 7); ctx.fill(); ctx.stroke();
      ctx.strokeStyle = ic; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(EL[0], EL[1], 9, 0, 7); ctx.fill(); ctx.stroke();
      var sh = P[1][0]; ctx.beginPath(); ctx.arc(sh[0], sh[1], 6, 0, 7); ctx.fill(); ctx.stroke();
    }

    // Labels.
    ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4'].forEach(function (s, k4) { text(ctx, s, X0 - 12, 50 + k4 * 44, n0, k4 < 3 ? ac : mc, 'right'); });
    text(ctx, 'imagery', 355, 308, n0, ac, 'center');
    text(ctx, 'right', 448, py(0.88) + 4, n1, ac); text(ctx, 'rest', 448, py(0.16) + 4, n1, mc); text(ctx, 'left', 448, py(0.08) + 6, n1, mc);
    text(ctx, 'threshold', X0 + 6, py(0.7) - 7, n1, mc); text(ctx, 'class probability', X0, 282, n1, mc); text(ctx, 'time', X1, 282, Math.max(n1, n2), mc, 'right');
    text(ctx, 'target', X1, 100, n2, mc, 'right'); text(ctx, 'response', X1, 132, n2, ac, 'right'); text(ctx, 'joint command', X0, 282, n2, mc);
    text(ctx, 'elbow', EL[0] - 22, EL[1] + 30, n3, mc, 'right'); text(ctx, 'rest', 486, EL[1] + 22, n3, mc, 'right');
    var lr = (th / 2) * Math.PI / 180; text(ctx, '\u03b8 ' + Math.round(th) + '\u00b0', EL[0] + 108 * Math.cos(lr) + 6, EL[1] - 108 * Math.sin(lr) + 4, n3, ac);

    // Hover readout.
    var hx = built.hx, stage = Math.round(f);
    if (hx != null) {
      var rd = null, dot = null;
      if (stage < 3) {
        var jx = 0, best = 1e9; for (var j3 = 0; j3 < N; j3++) { var dd = Math.abs(P[0][j3][0] - hx); if (dd < best) { best = dd; jx = j3; } }
        dot = P[0][jx];
        if (best < 12) {
          ctx.globalAlpha = 0.6; ctx.strokeStyle = mc; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.moveTo(dot[0], 24); ctx.lineTo(dot[0], 290); ctx.stroke(); ctx.setLineDash([]);
          rd = stage === 0 ? 'FC3  ' + ((46 - dot[1]) / 13 * 20).toFixed(1) + ' \u00b5V'
             : stage === 1 ? 'p(right) ' + clamp((262 - dot[1]) / 214, 0, 1).toFixed(2)
             : 'y ' + ((250 - dot[1]) / 140).toFixed(2) + ' \u00d7 target';
        } else dot = null;
      } else { dot = P[0][N - 1]; rd = '\u03b8 ' + th.toFixed(1) + '\u00b0'; }
      if (dot && rd) {
        ctx.globalAlpha = 1; ctx.fillStyle = ac; ctx.beginPath(); ctx.arc(dot[0], dot[1], 4, 0, 7); ctx.fill();
        var tw = ctx.measureText(rd).width + 16, bx = clamp(dot[0] + 10, 6, W - tw - 6), by = clamp(dot[1] - 30, 6, H - 26);
        ctx.fillStyle = pal.surface; ctx.strokeStyle = pal.line; ctx.lineWidth = 1;
        ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(bx, by, tw, 22, 6); else ctx.rect(bx, by, tw, 22); ctx.fill(); ctx.stroke();
        ctx.fillStyle = ic; ctx.textAlign = 'left'; ctx.fillText(rd, bx + 8, by + 15);
      }
    }
    ctx.globalAlpha = 1;

    built.steps.forEach(function (s, k5) { s.classList.toggle('is-active', k5 === stage); s.classList.toggle('is-past', k5 < stage); });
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

  // Centre the pinned figure in the viewport without leaving a band above or below it.
  function centre() {
    var stick = built.story.firstChild, kids = [].slice.call(stick.children);
    var content = Math.max.apply(null, kids.map(function (k) { return k.offsetHeight; }));
    var off = Math.max(0, (stick.clientHeight - content) / 2);
    built.story.style.setProperty('--story-off', off + 'px');
  }
  // Played once, top to bottom. The first time the reader heads back up into it (or jumps
  // past it), settle on the last stage and collapse to an ordinary still figure, keeping
  // whatever is on screen exactly where it was.
  function finish() {
    if (built.done) return;
    var stick = built.story.firstChild, r = built.story.getBoundingClientRect(), vh = window.innerHeight;
    var sr = stick.getBoundingClientRect();
    var anchor = null;
    if (sr.bottom > 0 && sr.top < vh) anchor = stick;                       // figure on screen
    else if (r.bottom <= 0) anchor = built.story.parentNode.nextElementSibling; // story above the screen
    var y0 = anchor ? anchor.getBoundingClientRect().top : 0;
    built.done = true;
    built.story.classList.add('is-done');
    var fix = function () {
      if (!anchor) return;
      var target = window.scrollY + anchor.getBoundingClientRect().top - y0;
      if (Math.abs(window.scrollY - target) > 1) window.scrollTo({ top: target, behavior: 'instant' });
      built.lastY = window.scrollY;
    };
    fix(); requestAnimationFrame(fix);
    draw();
  }
  function onScroll() {
    if (!built.on || built.done) return;
    var y = window.scrollY, up = y < built.lastY - 2; built.lastY = y;
    if (!up) return;
    var r = built.story.getBoundingClientRect();
    if (r.top < 92 && r.bottom > 0) finish();
  }
  // An in-page link: collapse first, so the browser scrolls to the right place.
  function onClick(e) {
    if (!built.on || built.done) return;
    var a = e.target.closest && e.target.closest('a[href^="#"]');
    if (!a) return;
    var id = a.getAttribute('href').slice(1), el = id && document.getElementById(id);
    if (el && (built.story.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) && !built.story.contains(el)) finish();
    else if (el && built.story.getBoundingClientRect().bottom <= 0) finish();
  }

  function enable() {
    if (!built) {
      built = build();
      new IntersectionObserver(function (e) { built.visible = e[0].isIntersecting; kick(); }).observe(built.story);
      window.addEventListener('resize', function () { if (built.on) { size(); centre(); draw(); } });
      built.lastY = window.scrollY;
      window.addEventListener('scroll', onScroll, { passive: true });
      document.addEventListener('click', onClick, true);
      built.cv.addEventListener('pointermove', function (e) { var r = built.cv.getBoundingClientRect(); built.hx = (e.clientX - r.left) / r.width * W; });
      built.cv.addEventListener('pointerleave', function () { built.hx = null; });
      document.addEventListener('visibilitychange', kick);
      new MutationObserver(function () { palette(); if (built.on) draw(); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { palette(); if (built.on) { centre(); draw(); } });
    }
    built.on = true;
    document.documentElement.classList.add('has-story');
    palette(); size(); centre(); draw(); kick();
    // Arriving past it (a link to a later section, a reload further down): show it finished.
    var h = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (h && !built.story.contains(h) && (built.story.compareDocumentPosition(h) & Node.DOCUMENT_POSITION_FOLLOWING)) {
      finish(); requestAnimationFrame(function () { h.scrollIntoView({ behavior: 'instant' }); });
    } else if (built.story.getBoundingClientRect().bottom <= 0) finish();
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
