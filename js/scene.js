// The living sky: one canvas draws the landscape, the 24-hour ring and the sun.
const TAU = Math.PI * 2;
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => {
  const x = hex(a), y = hex(b);
  return `rgb(${x.map((v, i) => Math.round(lerp(v, y[i], t))).join(",")})`;
};

// Each theme moves between two skies as the estimate rises: [low, high]
const SKIES = {
  dark: {
    top: ["#0a1430", "#1d3270"],
    mid: ["#22336b", "#8a5a9c"],
    low: ["#6a4f86", "#ff9e6d"],
    hills: [["#263a70", "#7a4a78"], ["#1b2c5a", "#4c3766"], ["#122148", "#2a2a56"], ["#0b1630", "#0b1630"]],
    stars: 1,
    track: "rgba(255,248,238,.13)",
  },
  light: {
    top: ["#8fc4e6", "#5fb4ee"],
    mid: ["#c5e2ef", "#bfe6f8"],
    low: ["#f3ead8", "#ffe1ad"],
    hills: [["#a9cfc9", "#9fdcc0"], ["#86bcae", "#79cba5"], ["#b4d9c6", "#a9e0c0"], ["#e9f5ee", "#e9f5ee"]],
    stars: 0,
    track: "rgba(16,40,63,.12)",
  },
};
const ARCS = ["sleep", "move", "study", "screen"];

export function createScene(canvas, ringEl) {
  const ctx = canvas.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const now = { sleep: 0, move: 0, study: 0, screen: 0, unlocks: 0, stress: 0.2, light: 0.42, glow: 0.35, spin: 0 };
  const goal = { sleep: 7, move: 1, study: 3, screen: 5, unlocks: 170, stress: 0.2, light: 0.42, glow: 0.35, spin: 0 };
  let W = 0, H = 0, ring = { x: 0, y: 0, r: 100 }, colours = {}, theme = "dark";
  let copy = null, mx = 0, px = 0, t = 0, last = 0, raf = 0, visible = true, bursts = [], spinAngle = 0;

  const rand = ((s) => () => (s = (s * 16807) % 2147483647) / 2147483647)(77);
  const stars = Array.from({ length: 170 }, () => ({ x: rand(), y: rand() * 0.72, s: 0.5 + rand() * 1.5, p: rand() * TAU }));
  const sparks = Array.from({ length: 60 }, () => ({ a: rand() * TAU, v: 0.1 + rand() * 0.3, o: rand() * TAU, d: rand() }));
  const motes = Array.from({ length: 26 }, () => ({ x: rand(), y: 0.55 + rand() * 0.4, p: rand() * TAU, s: 1 + rand() * 2 }));

  function readTheme() {
    theme = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    const cs = getComputedStyle(document.documentElement);
    for (const k of [...ARCS, "unlocks"]) colours[k] = cs.getPropertyValue(`--${k}`).trim();
  }

  function measure() {
    const stage = document.getElementById("stage").getBoundingClientRect();
    const box = ringEl.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    W = document.documentElement.clientWidth;
    H = Math.round(stage.bottom + window.scrollY);
    canvas.style.height = `${H}px`;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const c = document.querySelector(".stage-copy").getBoundingClientRect();
    copy = { l: c.left - 16, r: c.right, t: c.top + window.scrollY - 10, b: c.bottom + window.scrollY + 10 };
    ring = { x: box.left + box.width / 2, y: box.top + window.scrollY + box.height / 2, r: box.width / 2 };
  }

  const behindText = (x, y) => copy && x > copy.l && x < copy.r && y > copy.t && y < copy.b;

  function drawSky() {
    const s = SKIES[theme], L = now.light;
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, mix(...s.top, L));
    g.addColorStop(0.5, mix(...s.mid, L));
    g.addColorStop(0.88, mix(...s.low, L));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);

    if (s.stars) {
      ctx.fillStyle = "#fff8ee";
      for (const p of stars) {
        if (behindText(p.x * W, p.y * H)) continue;
        ctx.globalAlpha = clamp((1.15 - L) * (0.4 + 0.45 * Math.sin(t * 1.3 + p.p)), 0, 0.9);
        ctx.beginPath();
        ctx.arc(p.x * W + px * 6, p.y * H, p.s, 0, TAU);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = "#ffffff";
      [[0.5, 0.1, 1], [0.9, 0.2, 1.35], [0.08, 0.035, 0.8], [0.62, 0.42, 0.75]].forEach(([fx, fy, size], i) => {
        const cx = (((fx + t * 0.0035 * (1 + i * 0.25)) % 1.25) - 0.1) * W, cy = H * fy + 20, u = 30 * size * clamp(W / 1100, 0.5, 1);
        ctx.globalAlpha = W < 700 ? 0.32 : 0.62;
        ctx.beginPath();
        for (const [ox, oy, rad] of [[-2.1, 0, 0.8], [-1, -0.55, 1.15], [0.45, -0.85, 1.45], [1.75, -0.2, 1]]) {
          ctx.moveTo(cx + ox * u + rad * u, cy + oy * u);
          ctx.arc(cx + ox * u, cy + oy * u, rad * u, 0, TAU);
        }
        ctx.roundRect(cx - 2.9 * u, cy - 0.1 * u, 5.65 * u, 0.9 * u, 0.45 * u);
        ctx.fill();
      });
      ctx.globalAlpha = 1;
    }

    const R = ring.r * lerp(1.7, 3.3, now.glow);
    const halo = ctx.createRadialGradient(ring.x, ring.y, ring.r * 0.3, ring.x, ring.y, R);
    const h = theme === "dark" ? "255,165,112" : "255,232,178";
    halo.addColorStop(0, `rgba(${h},${lerp(0.35, 0.8, now.glow)})`);
    halo.addColorStop(0.45, `rgba(${h},${lerp(0.09, 0.3, now.glow)})`);
    halo.addColorStop(1, `rgba(${h},0)`);
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, W, H);
  }

  function drawHills() {
    const s = SKIES[theme];
    s.hills.forEach((pair, i) => {
      const base = H - [185, 130, 78, 26][i], amp = [52, 42, 28, 12][i], f = [0.0042, 0.0056, 0.0072, 0.009][i];
      const shift = px * (10 + i * 14);
      ctx.fillStyle = mix(...pair, now.light);
      ctx.beginPath();
      ctx.moveTo(0, H);
      for (let x = 0; x <= W + 12; x += 12) {
        const u = x + shift + i * 713;
        ctx.lineTo(x, base + Math.sin(u * f) * amp + Math.sin(u * f * 2.3 + i) * amp * 0.35);
      }
      ctx.lineTo(W, H);
      ctx.fill();
    });
    ctx.fillStyle = theme === "dark" ? "#ffd9a0" : "#ffffff";
    for (const m of motes) {
      if (behindText(((m.x + t * 0.003) % 1) * W, H * m.y)) continue;
      ctx.globalAlpha = 0.25 + 0.35 * Math.sin(t * 0.9 + m.p) ** 2;
      ctx.beginPath();
      ctx.arc(((m.x + t * 0.003) % 1) * W, H * m.y + Math.sin(t * 0.5 + m.p) * 14, m.s, 0, TAU);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawRing() {
    const { x, y, r } = ring;
    const rr = r * 0.83, w = r * 0.13;
    ctx.save();
    ctx.translate(x, y);

    // Sun: calm when stress is low, restless when it is high
    const sunR = r * 0.52 * (1 + now.glow * 0.1 + 0.012 * Math.sin(t * 1.4));
    const amp = lerp(0.006, 0.042, now.stress), speed = lerp(0.6, 2.6, now.stress);
    for (let layer = 2; layer >= 0; layer--) {
      const R = sunR * (1 + layer * 0.1);
      ctx.beginPath();
      for (let i = 0; i <= 120; i++) {
        const a = (i / 120) * TAU;
        const k = 1 + amp * (Math.sin(a * 5 + t * speed + layer) + 0.7 * Math.sin(a * 8 - t * speed * 1.3 + layer * 2));
        ctx[i ? "lineTo" : "moveTo"](Math.cos(a) * R * k, Math.sin(a) * R * k);
      }
      if (layer) {
        ctx.fillStyle = `rgba(255,196,128,${0.16 + now.glow * 0.08})`;
      } else {
        const g = ctx.createLinearGradient(0, -R, 0, R);
        g.addColorStop(0, "#fff0cf");
        g.addColorStop(0.55, "#ffcf86");
        g.addColorStop(1, "#ff9d66");
        ctx.fillStyle = g;
      }
      ctx.fill();
    }

    // 24-hour track with hour ticks
    ctx.lineWidth = w;
    ctx.strokeStyle = SKIES[theme].track;
    ctx.beginPath();
    ctx.arc(0, 0, rr, 0, TAU);
    ctx.stroke();
    ctx.strokeStyle = theme === "dark" ? "rgba(255,248,238,.5)" : "rgba(16,40,63,.45)";
    for (let h = 0; h < 24; h++) {
      const a = (h / 24) * TAU - Math.PI / 2, big = h % 6 === 0;
      ctx.lineWidth = big ? 2.5 : 1.2;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * r * 0.935, Math.sin(a) * r * 0.935);
      ctx.lineTo(Math.cos(a) * r * (big ? 0.985 : 0.96), Math.sin(a) * r * (big ? 0.985 : 0.96));
      ctx.stroke();
    }

    // Habits as arcs, starting at the top
    const total = ARCS.reduce((s, k) => s + now[k], 0);
    const scale = total > 24 ? 24 / total : 1;
    let a = -Math.PI / 2 + spinAngle;
    ctx.lineCap = "round";
    ctx.lineWidth = w;
    const cap = w / 2 / rr;
    for (const k of ARCS) {
      const len = ((now[k] * scale) / 24) * TAU;
      if (len > 0.012) {
        ctx.strokeStyle = colours[k];
        const trim = cap + 0.01, long = len > trim * 2;
        ctx.lineWidth = long ? w : Math.max(7, w * (len / (trim * 2)));
        const from = long ? a + trim : a + len / 2;
        ctx.beginPath();
        ctx.arc(0, 0, rr, from, long ? a + len - trim : from + 0.002);
        ctx.stroke();
      }
      a += len;
    }

    // Every spark is about six phone unlocks
    const count = clamp(now.unlocks / 6, 0, sparks.length);
    ctx.fillStyle = colours.unlocks;
    for (let i = 0; i < count; i++) {
      const s = sparks[i], ang = s.a + t * s.v;
      const d = r * (0.665 + 0.035 * Math.sin(t * 2.2 + s.o) + s.d * 0.03);
      ctx.globalAlpha = clamp(count - i, 0, 1) * (0.45 + 0.5 * Math.abs(Math.sin(t * 2 + s.o)));
      ctx.beginPath();
      ctx.arc(Math.cos(ang) * d, Math.sin(ang) * d, 1.4 + s.d * 1.8, 0, TAU);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    bursts = bursts.filter((b) => b.life > 0);
    for (const b of bursts) {
      ctx.globalAlpha = b.life;
      ctx.fillStyle = b.c;
      ctx.beginPath();
      ctx.arc(Math.cos(b.a) * b.d, Math.sin(b.a) * b.d, b.s, 0, TAU);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.restore();
  }

  function draw() {
    drawSky();
    drawHills();
    drawRing();
  }

  function frame(ts) {
    raf = 0;
    const dt = Math.min(0.05, (ts - (last || ts)) / 1000);
    last = ts;
    t += dt;
    const k = 1 - Math.exp(-dt * 5), slow = 1 - Math.exp(-dt * 1.7);
    for (const key in goal) now[key] = lerp(now[key], goal[key], key === "light" || key === "glow" ? slow : k);
    px = lerp(px, mx, 1 - Math.exp(-dt * 3));
    spinAngle = now.spin > 0.02 ? spinAngle + dt * now.spin * 5 : lerp(spinAngle, Math.round(spinAngle / TAU) * TAU, k);
    for (const b of bursts) { b.d += b.v * dt; b.v *= 0.985; b.life -= dt * 0.55; }
    draw();
    queue();
  }
  function queue() {
    if (!raf && visible && !document.hidden && !reduced.matches) raf = requestAnimationFrame(frame);
  }
  function still() { Object.assign(now, goal, { spin: 0 }); spinAngle = 0; bursts = []; draw(); }
  function refresh() { measure(); readTheme(); if (reduced.matches) still(); else { last = 0; draw(); queue(); } }

  new ResizeObserver(refresh).observe(document.getElementById("stage"));
  window.addEventListener("resize", refresh);
  window.addEventListener("pointermove", (e) => { mx = e.clientX / W - 0.5; }, { passive: true });
  document.addEventListener("visibilitychange", () => { last = 0; queue(); });
  reduced.addEventListener("change", refresh);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; last = 0; queue(); }).observe(canvas);
  refresh();

  return {
    refresh,
    setDay(day) { Object.assign(goal, day); if (reduced.matches) still(); },
    setThinking(on) { goal.spin = on ? 1 : 0; },
    setScore(score) {
      const s = score == null ? null : clamp((score - 3) / 6, 0, 1);
      goal.light = s == null ? 0.42 : s;
      goal.glow = s == null ? 0.35 : lerp(0.35, 1, s);
      if (s != null && !reduced.matches) {
        for (let i = 0; i < 70; i++) {
          bursts.push({ a: Math.random() * TAU, d: ring.r * 0.6, v: 70 + Math.random() * 260, s: 1.5 + Math.random() * 3.5, life: 0.6 + Math.random() * 0.6, c: colours[ARCS[i % 4]] });
        }
      }
      if (reduced.matches) still();
    },
  };
}
