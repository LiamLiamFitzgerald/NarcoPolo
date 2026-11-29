// Europe overview: a flat map with a month replay, and a 3D view of the same grid.
// Draws europe.json (real GFW data, 0.25-degree cells) and nothing else. Loaded when the Europe screen opens.
(() => {
"use strict";
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tok = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const LAYERS = {
  dark: { label: "Radar vessels with no AIS", val: c => c[4], unit: "detections" },
  slow: { label: "Ship slowdowns", val: c => c[2], unit: "slow ship-hours" },
  share: { label: "Share with no AIS", val: c => (c[4] + c[5] >= 5 ? c[4] / (c[4] + c[5]) : null), unit: "of radar vessels" },
};
// pastel ramp, light to strong (same feel as the 3D view)
const RAMP = ["#e8eefc", "#c7d6fa", "#9fb8f2", "#7b9be8", "#f3b07a", "#f08a4b", "#e8590c"];
const ramp = q => RAMP[Math.max(0, Math.min(RAMP.length - 1, Math.floor(q * RAMP.length)))];
// value -> 0..1 by rank among the non-zero cells, cubed so only the busiest tenth looks hot
function scaler(vals, share) {
  if (share) return v => (v > 0 ? v : 0);
  const pos = vals.filter(v => v > 0).sort((a, b) => a - b), n = pos.length;
  return v => { if (!(v > 0) || !n) return 0; let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (pos[m] < v) lo = m + 1; else hi = m; } return Math.max(0.02, (lo / n) ** 3); };
}
const ll = h => `${h.lat.toFixed(1)}° N ${Math.abs(h.lon).toFixed(1)}° ${h.lon < 0 ? "W" : "E"}`;

function start(host, D) {
  host.replaceChildren();
  host.innerHTML = `
    <div class="eu-bar">
      <div class="segmented" role="group" aria-label="View"><button type="button" class="chip" data-v="map" aria-pressed="true">Map</button><button type="button" class="chip" data-v="3d" aria-pressed="false">3D</button></div>
      <div class="segmented eu-layers" role="group" aria-label="Layer">${Object.entries(LAYERS).map(([k, l], i) => `<button type="button" class="chip" data-l="${k}" aria-pressed="${!i}">${l.label}</button>`).join("")}</div>
    </div>
    <div class="eu-body">
      <div class="eu-stage"><canvas class="eu-map"></canvas><div class="eu-3d" hidden></div><div class="eu-tip" hidden></div></div>
      <aside class="eu-side">
        <h3>Europe at a glance</h3>
        <p class="eu-big"><b>${D.totals.dark.toLocaleString("en-IE")}</b> radar vessels with no AIS</p>
        <p class="muted">${(D.totals.dark + D.totals.matched).toLocaleString("en-IE")} Sentinel-1 radar detections, ${D.months[0]} to ${D.months[D.months.length - 1]}; ${Math.round(D.totals.ship_hours / 1e6)} million cargo and carrier ship-hours.</p>
        <h3>Replay by month</h3>
        <div class="eu-replay"><button type="button" class="tonal-btn eu-play">Play</button><input type="range" class="eu-month" min="-1" max="${D.months.length - 1}" value="-1" aria-label="Month"><span class="eu-mlabel">All months</span></div>
        <canvas class="eu-spark" aria-hidden="true"></canvas>
        <h3>Most radar vessels with no AIS</h3>
        <ol class="eu-hot">${D.hot.map((h, i) => `<li><button type="button" class="link-btn" data-i="${i}">${ll(h)}</button><span>${h.dark.toLocaleString("en-IE")} · ${Math.round(h.share * 100)}% with no AIS</span></li>`).join("")}</ol>
        <p class="muted">Unusual, worth a look, nothing more: some are offshore platforms or wind farms the radar sees as vessels, or anchorages outside AIS coverage.</p>
      </aside>
    </div>`;
  const $ = s => host.querySelector(s);
  const canvas = $(".eu-map"), box3d = $(".eu-3d"), tip = $(".eu-tip");
  let layer = "dark", month = -1, playing = null, three = null, focus = null;
  const [lon0, lat0, lon1, lat1] = D.bbox, k = Math.cos(((lat0 + lat1) / 2) * Math.PI / 180);
  const byMonth = m => { const o = new Map(); for (const [c, n] of D.monthly[D.months[m]] || []) o.set(c, n); return o; };
  const valueOf = c => {
    if (month < 0 || layer !== "dark") return LAYERS[layer].val(c);
    return mm.get(c[0] * D.ny + c[1]) || 0;
  };
  let mm = new Map();

  // ---------- flat map ----------
  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio);
    canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const s = Math.min(w / ((lon1 - lon0) * k), h / (lat1 - lat0)), ox = (w - (lon1 - lon0) * k * s) / 2, oy = (h - (lat1 - lat0) * s) / 2;
    const P = (lon, lat) => [ox + (lon - lon0) * k * s, oy + (lat1 - lat) * s];
    canvas._P = P; canvas._s = s;
    g.fillStyle = tok("--s3-bg") || "#f4f7fd"; g.fillRect(0, 0, w, h);
    const vals = D.cells.map(valueOf), sc = scaler(vals, layer === "share");
    const cw = D.grid * k * s + 0.6, ch = D.grid * s + 0.6;
    D.cells.forEach((c, i) => {
      const v = vals[i]; if (!(v > 0)) return;
      const q = sc(v);
      const [x, y] = P(lon0 + c[0] * D.grid, lat0 + (c[1] + 1) * D.grid);
      g.fillStyle = ramp(q); g.fillRect(x, y, cw, ch);
    });
    g.fillStyle = tok("--s3-land-lo") || "#f1ede4"; g.strokeStyle = tok("--md-outline") || "#999"; g.lineWidth = 0.6;
    for (const p of D.land) { g.beginPath(); p.forEach(([a, b], n) => { const [x, y] = P(a, b); n ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); g.fill(); g.stroke(); }
    D.hot.forEach((hs, i) => {
      const [x, y] = P(hs.lon, hs.lat);
      g.beginPath(); g.arc(x, y, focus === i ? 9 : 6, 0, 7); g.lineWidth = 2; g.strokeStyle = "#e8590c"; g.stroke();
      g.fillStyle = "#7a2e06"; g.font = "600 11px system-ui"; g.fillText(String(i + 1), x + 8, y - 6);
    });
  }
  canvas.addEventListener("pointermove", e => {
    if (!canvas._P) return;
    const r = canvas.getBoundingClientRect(), [x0, y0] = canvas._P(lon0, lat1), s = canvas._s;
    const lon = lon0 + (e.clientX - r.left - x0) / (k * s), lat = lat1 - (e.clientY - r.top - y0) / s;
    const i = Math.floor((lon - lon0) / D.grid), j = Math.floor((lat - lat0) / D.grid);
    const c = D.cells.find(c => c[0] === i && c[1] === j);
    if (!c) { tip.hidden = true; return; }
    tip.hidden = false; tip.style.left = `${e.clientX - r.left + 14}px`; tip.style.top = `${e.clientY - r.top + 14}px`;
    tip.innerHTML = `<b>${lat.toFixed(2)}° N ${Math.abs(lon).toFixed(2)}° ${lon < 0 ? "W" : "E"}</b><br>${c[4]} radar vessels with no AIS, ${c[5]} with AIS<br>${Math.round(c[2]).toLocaleString("en-IE")} slow ship-hours`;
  });
  canvas.addEventListener("pointerleave", () => { tip.hidden = true; });

  // ---------- month replay and sparkline ----------
  function spark() {
    const c = $(".eu-spark"), w = c.clientWidth, h = c.clientHeight, dpr = Math.min(2, devicePixelRatio);
    c.width = w * dpr; c.height = h * dpr; const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const v = D.months.map(m => D.month_total[m] || 0), mx = Math.max(1, ...v), bw = w / v.length;
    v.forEach((n, i) => { g.fillStyle = i === month ? "#e8590c" : "#9fb8f2"; const bh = (h - 4) * n / mx; g.fillRect(i * bw + 1, h - bh, bw - 2, bh); });
  }
  function setMonth(m) {
    month = m; mm = m >= 0 ? byMonth(m) : new Map();
    $(".eu-month").value = m; $(".eu-mlabel").textContent = m < 0 ? "All months" : D.months[m];
    if (m >= 0 && layer !== "dark") setLayer("dark");
    draw(); spark(); if (three) three.update();
  }
  $(".eu-month").oninput = e => setMonth(+e.target.value);
  $(".eu-play").onclick = () => {
    if (playing) { clearInterval(playing); playing = null; $(".eu-play").textContent = "Play"; return; }
    $(".eu-play").textContent = "Pause";
    playing = setInterval(() => setMonth(month >= D.months.length - 1 ? 0 : month + 1), 900);
  };
  function setLayer(l) {
    layer = l; host.querySelectorAll("[data-l]").forEach(b => b.setAttribute("aria-pressed", b.dataset.l === l));
    if (l !== "dark" && month >= 0) { month = -1; mm = new Map(); $(".eu-month").value = -1; $(".eu-mlabel").textContent = "All months"; spark(); }
    draw(); if (three) three.update();
  }
  host.querySelectorAll("[data-l]").forEach(b => b.onclick = () => setLayer(b.dataset.l));
  host.querySelectorAll(".eu-hot button").forEach(b => b.onclick = () => { focus = +b.dataset.i; draw(); if (three) three.fly(D.hot[focus]); });

  // ---------- 3D ----------
  function make3d() {
    const THREE = window.THREE, W = (lon1 - lon0) * k, H = lat1 - lat0, S = 10; // 10 scene units per degree
    const X = lon => ((lon - lon0) * k - W / 2) * S, Z = lat => -((lat - lat0) - H / 2) * S;
    const renderer = new THREE.WebGLRenderer({ antialias: true }); renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    box3d.append(renderer.domElement);
    const scene = new THREE.Scene(), bg = new THREE.Color(tok("--s3-bg") || "#f4f7fd");
    renderer.setClearColor(bg, 1); scene.fog = new THREE.Fog(bg, 300, 900);
    const camera = new THREE.PerspectiveCamera(40, 1, 5, 2000); camera.position.set(-40, 230, 300);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.autoRotate = !matchMedia("(prefers-reduced-motion: reduce)").matches; controls.autoRotateSpeed = 0.4;
    controls.maxPolarAngle = Math.PI * 0.46; controls.target.set(0, 0, 20);
    // land: flat shapes with an outline
        const edgeMat = new THREE.LineBasicMaterial({ color: "#5b6b86" }); // coastline as lines only: a filled land layer fought the columns for depth
    for (const p of D.land) {
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(p.map(([a, b]) => new THREE.Vector3(X(a), 0.2, Z(b)))), edgeMat));
    }
    const sea = new THREE.Mesh(new THREE.PlaneGeometry(W * S + 60, H * S + 60), new THREE.MeshBasicMaterial({ color: "#dfe8fb" }));
    sea.rotation.x = -Math.PI / 2; sea.position.y = -1; scene.add(sea); // below the land, so the two never flicker
    // columns: one per cell, height and colour from the layer
    const geo = new THREE.BoxGeometry(D.grid * k * S * 0.82, 1, D.grid * S * 0.82); geo.translate(0, 0.5, 0);
    const cols = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial(), D.cells.length); scene.add(cols);
    const dummy = new THREE.Object3D(), col = new THREE.Color();
    function update() {
      const vals = D.cells.map(valueOf), sc = scaler(vals, layer === "share");
      D.cells.forEach((c, i) => {
        const v = vals[i], q = sc(v);
        dummy.position.set(X(lon0 + (c[0] + 0.5) * D.grid), 0.2, Z(lat0 + (c[1] + 0.5) * D.grid));
        if (q > 0) dummy.scale.set(1, 0.3 + 22 * q, 1); else dummy.scale.set(0, 0, 0); /* empty cells draw nothing */ dummy.updateMatrix(); cols.setMatrixAt(i, dummy.matrix);
        cols.setColorAt(i, col.set(ramp(q)));
      });
      cols.instanceMatrix.needsUpdate = true; if (cols.instanceColor) cols.instanceColor.needsUpdate = true;
    }
    update();
    // hotspot beacons
    const beacons = D.hot.map((h, i) => {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 1.4, 40, 12, 1, true), new THREE.MeshBasicMaterial({ color: "#ff7a1a", transparent: true, opacity: 0.35, depthWrite: false }));
      m.geometry.translate(0, 20, 0); m.position.set(X(h.lon), 0, Z(h.lat)); scene.add(m); return m;
    });
    let fly = null;
    function resize() { const w = box3d.clientWidth, h = box3d.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
    new ResizeObserver(resize).observe(box3d); resize();
    const clock = new THREE.Clock();
    (function frame() {
      requestAnimationFrame(frame);
      if (box3d.hidden || !host.offsetParent) return;
      const t = clock.getElapsedTime();
      beacons.forEach((b, i) => { b.material.opacity = 0.25 + 0.2 * Math.sin(t * 2 + i); });
      if (fly) { controls.target.lerp(fly, 0.06); camera.position.lerp(fly.clone().add(new THREE.Vector3(-20, 70, 90)), 0.05); if (camera.position.distanceTo(fly.clone().add(new THREE.Vector3(-20, 70, 90))) < 1) fly = null; }
      controls.update(); renderer.render(scene, camera);
    })();
    return { update, fly: h => { fly = new THREE.Vector3(X(h.lon), 0, Z(h.lat)); controls.autoRotate = false; } };
  }
  host.querySelectorAll("[data-v]").forEach(b => b.onclick = () => {
    const is3d = b.dataset.v === "3d";
    host.querySelectorAll("[data-v]").forEach(x => x.setAttribute("aria-pressed", x === b));
    canvas.hidden = is3d; box3d.hidden = !is3d; tip.hidden = true;
    if (is3d && !three) {
      try { three = make3d(); } catch (e) { box3d.textContent = "3D needs WebGL, which this browser does not offer."; }
    }
    if (!is3d) draw();
  });
  new ResizeObserver(() => { if (!canvas.hidden) draw(); spark(); }).observe(host);
  draw(); spark();
}
window.NPEU = { start };
})();
