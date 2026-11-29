// 3D view of the last 21 days (#409). Loaded by index.html only when the "3D view" screen opens, after the
// vendored three.js r128 files. Draws snapshot.cells.scene3d and nothing else: every label, score and
// position comes from the pipeline; this file only places, colours and animates them. Every colour is a
// token from index.html's token block (read with getComputedStyle), so the light and dark themes apply.
(() => {
"use strict";
const THREE = window.THREE;

// Words shown in the scene. Hypotheses are always "Possible: ..., worth checking" (language rule).
const TYPE = { small: "Small boat", medium: "Fishing-size vessel", large: "Large vessel", slowdown: "Cargo/carrier ship slowing" };
const LENS_OF = { "Pattern consistent with a drop-off": "dropoff", "Pattern consistent with illegal fishing": "fisheries" };
const ACT_TOKEN = {
  "Pattern consistent with a drop-off": "--s3-act-dropoff", "Pattern consistent with illegal fishing": "--s3-act-fishing",
  "Routine (harbour / anchorage / lane)": "--s3-act-routine", "Unexplained": "--s3-act-unexplained",
};
const activityText = a => LENS_OF[a] ? `Possible: ${a.toLowerCase()}, worth checking` : a === "Unexplained" ? "Unexplained, worth checking" : a;
const PHASES = [
  ["Ingest", "The last 21 days arrive as pings: ship slowdowns from AIS, and radar vessels with no AIS behind them."],
  ["Expected", "Each 2 km cell has its own forecast normal. Column height: expected ship slowdowns per day."],
  ["Unusual", "Cells the detectors rate unusual turn orange. Sites rise where the evidence stacks up: worth checking, not proof."],
  ["Link", "A ship slows, then a small boat with no AIS appears nearby within days: the pattern the pipeline scores."],
  ["Patrol", "The planner turns the shortlist into one ship route and one aircraft sweep."],
];
const TARGET = { grow: [0.15, 1, 1, 0.8, 0.6], hot: [0, 0, 1, 0.8, 0.7], sites: [0, 0, 1, 0.7, 1], links: [0.15, 0, 0.2, 1, 0.3],
  route: [0, 0, 0, 0.2, 1], pings: [1, 0.5, 0.6, 0.9, 0.4], scan: [1, 0.4, 0.3, 0.3, 0.2] };

const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tok = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const lerp = (a, b, k) => a + (b - a) * k;
const hash = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
function vnoise(x, y) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
const fbm = (x, y) => { let s = 0, a = 0.5, f = 1; for (let i = 0; i < 5; i++) { s += a * vnoise(x * f, y * f); f *= 2.03; a *= 0.5; } return s; };
function inPoly(x, y, poly) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) c = !c;
  }
  return c;
}
const fmtTime = iso => iso.replace("T", " ").slice(0, 16) + " UTC";

function start(host, snap, opts = {}) {
  const D = snap.cells.scene3d, reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const W = D.grid.nx * D.grid.cell_km, H = D.grid.ny * D.grid.cell_km; // km
  const toX = x => x - W / 2, toZ = y => -(y - H / 2);
  const inLand = (x, y) => D.land.some(p => inPoly(x, y, p));
  let lens = opts.lens || "dropoff";
  const paints = []; // [object, setter(colour string)] re-applied when the theme changes
  const paint = (token, set) => { paints.push([token, set]); set(tok(token)); };
  const mat = (token, extra = {}) => { const m = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, ...extra }); paint(token, c => m.color.set(c)); return m; };
  const lineMat = (token, extra = {}) => { const m = new THREE.LineBasicMaterial({ transparent: true, ...extra }); paint(token, c => m.color.set(c)); return m; };

  // ---------- HUD ----------
  host.replaceChildren();
  const stage = el("div", "s3-stage"); host.append(stage);
  const top = el("div", "s3-hud s3-top");
  const rail = el("div", "s3-phases"); rail.setAttribute("role", "group"); rail.setAttribute("aria-label", "Pipeline stage");
  const btns = PHASES.map(([name], i) => { const b = el("button", "chip", `${i + 1} · ${name}`); b.type = "button"; rail.append(b); return b; });
  const ctrl = el("div", "s3-ctrl");
  const mk = (txt, label) => { const b = el("button", "tonal-btn", txt); b.type = "button"; b.setAttribute("aria-pressed", "false"); if (label) b.setAttribute("aria-label", label); ctrl.append(b); return b; };
  const bCharts = mk("Show charts"), bPause = mk("Pause"), bCam = mk(reduce ? "Auto camera" : "Free camera");
  top.append(rail, ctrl);
  const left = el("div", "s3-hud s3-left");
  const stats = el("div", "s3-panel");
  const stat = (label) => { const r = el("div", "s3-stat", `<span>${label}</span><b></b>`); stats.append(r); return r.querySelector("b"); };
  const sDay = stat("Replay day"), sEv = stat("Events shown"), sCe = stat("Cells scored"), sSi = stat("Sites shown"), sPl = stat("Ship route");
  const phaseTxt = el("div", "s3-panel s3-phase"); phaseTxt.setAttribute("aria-live", "polite");
  const alertP = el("div", "s3-panel s3-alert");
  left.append(stats, phaseTxt, alertP);
  const right = el("div", "s3-hud s3-right");
  const sched = el("div", "s3-panel");
  sched.innerHTML = `<h3>Next 7 days · radar passes</h3><p class="muted">Not available yet: no stage file gives future radar passes, so none are shown rather than guessed.</p><h3>Watch list · unusual cells</h3><ul class="s3-watch"></ul>`;
  const watch = sched.querySelector("ul");
  const outl = D.outliers.slice(0, 4);
  watch.innerHTML = outl.length ? outl.map(o => `<li><i class="s3-hexdot"></i>${esc(o.cell_id)} · U ${o.U == null ? "n/a" : o.U.toFixed(2)}${o.bh_flag ? " · flagged" : ""}${o.known ? ` · in a known ${esc(o.known)}` : ""}</li>`).join("") : "<li>No unusual cells in these 21 days.</li>";
  right.append(sched);
  const charts = [["Radar passes per day", "passes"], ["Cells rated unusual per day", "unusual_cells"], ["Top site: weight of each link (oldest first)", "links"]]
    .map(([title, key]) => { const p = el("div", "s3-panel s3-chart", `<h3>${title}</h3>`); const cv = el("canvas"); p.append(cv); right.append(p); return { cv, key }; });
  const legend = el("div", "s3-hud s3-legend");
  const LEG = [["--s3-col-hi", "Where ships usually slow"], ["--s3-known", "Harbour / anchorage"], ["--s3-lane", "Shipping lane"], ["--s3-outlier", "Unusual cell"],
    ["--s3-site", "Site worth checking"], ["--s3-act-dropoff", "Possible drop-off"], ["--s3-act-fishing", "Possible dark fishing"], ["--s3-act-unexplained", "Unexplained"], ["--s3-ship", "Ship route"], ["--s3-air", "Aircraft"]];
  legend.innerHTML = LEG.map(([t, l]) => `<span><i style="background: var(${t})"></i>${l}</span>`).join("");
  const card = el("div", "s3-card"); card.hidden = true; card.setAttribute("role", "status");
  const labels = el("div", "s3-labels");
  host.append(labels, top, left, right, legend, card);

  // ---------- renderer ----------
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0, 0.0032);
  paint("--s3-bg", c => { renderer.setClearColor(c, 1); scene.fog.color.set(c); });
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 4000);
  const span = Math.max(W, H * 1.6);
  camera.position.set(-0.21 * span, 0.31 * span, 0.48 * span);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.47; controls.minDistance = 15; controls.maxDistance = span * 1.4;
  controls.autoRotate = !reduce; controls.autoRotateSpeed = 0.35;
  const composer = new THREE.EffectComposer(renderer);
  composer.addPass(new THREE.RenderPass(scene, camera));
  composer.addPass(new THREE.UnrealBloomPass(new THREE.Vector2(1, 1), 0.12, 0.3, 0.92));
  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); composer.setSize(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(host); resize();

  // ---------- land: a point scan, and the coastline ----------
  {
    const pos = [], col = [], step = Math.max(0.75, W / 260);
    const lo = new THREE.Color(), hi = new THREE.Color(), c = new THREE.Color();
    const hs = [];
    for (let x = 0; x <= W; x += step) {
      let coast = null;
      for (let y = 0; y <= H; y += step) {
        const jx = x + (hash(x, y) - 0.5) * 0.3, jy = y + (hash(y, x) - 0.5) * 0.3;
        if (!inLand(jx, jy)) { coast = null; continue; }
        if (coast === null) coast = jy;
        const rise = Math.min(1, Math.max(0.15, (jy - coast) / 6));
        const h = 0.15 + rise * (fbm(jx * 0.09, jy * 0.09) * 9 + fbm(jx * 0.4, jy * 0.4) * 1.2);
        pos.push(toX(jx), h, toZ(jy)); hs.push(h); col.push(0, 0, 0);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    const ca = new THREE.Float32BufferAttribute(col, 3); g.setAttribute("color", ca);
    const recolour = () => { lo.set(tok("--s3-land-lo")); hi.set(tok("--s3-land-hi")); hs.forEach((h, i) => { c.copy(lo).lerp(hi, Math.min(1, h / 7)); ca.setXYZ(i, c.r, c.g, c.b); }); ca.needsUpdate = true; };
    paint("--s3-land-lo", recolour);
    scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.42, vertexColors: true, transparent: true, opacity: 0.95 })));
    const coast = lineMat("--s3-coast", { opacity: 0.95 });
    for (const p of D.land) {
      const pts = p.filter(([x, y]) => x > 0.1 && x < W - 0.1 && y > 0.1 && y < H - 0.1).map(([x, y]) => new THREE.Vector3(toX(x), 0.12, toZ(y)));
      if (pts.length > 1) scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), coast));
    }
  }
  // ---------- sea floor and moving water ----------
  {
    const g = new THREE.PlaneGeometry(W + 40, H + 40, 110, 40); g.rotateX(-Math.PI / 2);
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) { const x = p.getX(i) + W / 2, y = -p.getZ(i) + H / 2; p.setY(i, -2.5 - Math.max(0, y < H / 2 ? H / 2 - y : 0) * 0.15 - fbm(x * 0.05, y * 0.05) * 3); }
    scene.add(new THREE.LineSegments(new THREE.WireframeGeometry(g), lineMat("--s3-seabed", { opacity: 0.55 })));
  }
  const water = (() => {
    const nx = 190, nz = 60, pos = new Float32Array(nx * nz * 3);
    let k = 0;
    for (let i = 0; i < nx; i++) for (let j = 0; j < nz; j++) {
      const wx = i * W / (nx - 1), wy = j * H / (nz - 1);
      pos[k++] = toX(wx); pos[k++] = inLand(wx, wy) ? -50 : 0; pos[k++] = toZ(wy);
    }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const m = new THREE.PointsMaterial({ size: 0.2, transparent: true, opacity: 0.5, depthWrite: false }); paint("--s3-water", c => m.color.set(c));
    scene.add(new THREE.Points(g, m)); return { g, pos };
  })();

  // ---------- forecast columns: expected slowdowns per day (instanced) ----------
  const cells = D.cells.filter(c => c[3] !== null);
  const maxMu = Math.max(1e-9, ...cells.map(c => c[3]));
  const colGeo = new THREE.BoxGeometry(D.grid.cell_km * 0.81, 1, D.grid.cell_km * 0.81); colGeo.translate(0, 0.5, 0);
  const cols = new THREE.InstancedMesh(colGeo, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.85 }), Math.max(1, cells.length));
  cols.count = cells.length;
  const colH = cells.map(c => 0.25 + 10 * c[3] / maxMu);
  const hotKeys = new Set(D.outliers.map(o => `${Math.floor(o.x / D.grid.cell_km)},${Math.floor(o.y / D.grid.cell_km)}`));
  const isHot = cells.map(c => hotKeys.has(`${c[0]},${c[1]}`));
  let baseCol = [], hotCol = [];
  paint("--s3-col-hi", () => {
    const lo = new THREE.Color(tok("--s3-col-lo")), hi = new THREE.Color(tok("--s3-col-hi")), hot = new THREE.Color(tok("--s3-hot")), bg = new THREE.Color(tok("--s3-bg"));
    baseCol = colH.map(h => lo.clone().lerp(hi, Math.min(1, h / 5)));
    hotCol = cells.map((c, i) => isHot[i] ? hot.clone() : baseCol[i].clone().lerp(bg, 0.55));
  });
  scene.add(cols);
  const dummy = new THREE.Object3D(), tmpC = new THREE.Color();
  function setCols(grow, hot, t) {
    cells.forEach((c, i) => {
      const pulse = isHot[i] && hot > 0.5 ? 1 + 0.18 * Math.sin(t * 4 + i) : 1;
      dummy.position.set(toX((c[0] + 0.5) * D.grid.cell_km), 0, toZ((c[1] + 0.5) * D.grid.cell_km));
      dummy.scale.set(1, Math.max(0.01, colH[i] * grow * pulse), 1);
      dummy.updateMatrix(); cols.setMatrixAt(i, dummy.matrix);
      tmpC.copy(baseCol[i]).lerp(hotCol[i], hot); cols.setColorAt(i, tmpC);
    });
    cols.instanceMatrix.needsUpdate = true; if (cols.instanceColor) cols.instanceColor.needsUpdate = true;
  }

  // ---------- known areas, lanes, piers ----------
  const discGeo = { harbour: new THREE.CircleGeometry(1.2, 32), anchorage: new THREE.CircleGeometry(1.2, 4) };
  const knownFill = mat("--s3-known", { opacity: 0.16 }), knownEdge = lineMat("--s3-known-edge");
  const pierMat = new THREE.MeshBasicMaterial(); paint("--s3-pier", c => pierMat.color.set(c));
  const pierGeo = new THREE.BoxGeometry(0.6, 0.6, 0.6);
  for (const k of D.known) {
    if (k.kind === "pier") { const m = new THREE.Mesh(pierGeo, pierMat); m.position.set(toX(k.x), 0.4, toZ(k.y)); scene.add(m); continue; }
    const disc = new THREE.Mesh(discGeo[k.kind], knownFill); disc.rotation.x = -Math.PI / 2; disc.position.set(toX(k.x), 0.08, toZ(k.y)); scene.add(disc);
    const edge = new THREE.LineLoop(new THREE.EdgesGeometry(discGeo[k.kind]), knownEdge); edge.rotation.x = -Math.PI / 2; edge.position.set(toX(k.x), 0.1, toZ(k.y)); scene.add(edge);
  }
  const laneMat = mat("--s3-lane", { opacity: 0.22 }), laneGeo = new THREE.PlaneGeometry(D.grid.cell_km * 0.85, D.grid.cell_km * 0.85);
  for (const [x, y] of D.lanes) { const m = new THREE.Mesh(laneGeo, laneMat); m.rotation.x = -Math.PI / 2; m.position.set(toX(x), 0.06, toZ(y)); scene.add(m); }

  // ---------- unusual cells: hexagons ----------
  const hexGeo = new THREE.CircleGeometry(2.4, 6), hexEdgeGeo = new THREE.EdgesGeometry(hexGeo);
  const hexLine = lineMat("--s3-outlier"), hexFill = mat("--s3-outlier", { opacity: 0.12 });
  const hexes = D.outliers.map((o, i) => {
    const hex = new THREE.LineLoop(hexEdgeGeo, hexLine); hex.rotation.x = -Math.PI / 2; hex.position.set(toX(o.x), 0.3, toZ(o.y)); scene.add(hex);
    const fill = new THREE.Mesh(hexGeo, hexFill); fill.rotation.x = -Math.PI / 2; fill.position.set(toX(o.x), 0.25, toZ(o.y)); scene.add(fill);
    return { hex, i };
  });
  const labelOf = (cls, text) => { const e = el("div", `s3-lbl ${cls}`); e.textContent = text; labels.append(e); return e; };
  const outLbl = D.outliers.length ? { el: labelOf("out", `Unusual cell · U ${D.outliers[0].U == null ? "n/a" : D.outliers[0].U.toFixed(2)}${D.outliers[0].bh_flag ? " · flagged" : ""}`), p: hexes[0].hex.position } : null;

  // ---------- sites: beams of light ----------
  const maxS = Math.max(1e-9, ...D.sites.map(s => s.S ?? 0));
  const sites = D.sites.map(s => {
    const h = s.S == null ? 10 : 6 + 16 * s.S / maxS;
    const g = new THREE.CylinderGeometry(0.22, 0.6, h, 12, 1, true); g.translate(0, h / 2, 0);
    const token = s.known ? "--s3-known" : s.lens === "fisheries" ? "--s3-act-fishing" : "--s3-site";
    const beam = new THREE.Mesh(g, mat(token, { opacity: 0 }));
    beam.position.set(toX(s.x), 0, toZ(s.y)); scene.add(beam);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.15, 40), mat(token, { opacity: 0 }));
    ring.rotation.x = -Math.PI / 2; ring.position.set(toX(s.x), 0.2, toZ(s.y)); scene.add(ring);
    return { s, beam, ring, h, el: null, rank: 0 };
  });
  const shownSites = () => sites.filter(x => lens === "both" || x.s.lens === lens);
  function siteLabels() {
    for (const x of sites) { if (x.el) x.el.remove(); x.el = null; x.rank = 0; }
    shownSites().forEach((x, r) => {
      x.rank = r + 1;
      if (r > 2) return;
      const s = x.s, what = s.lens === "fisheries" ? "dark fishing above normal" : `score ${s.S == null ? "n/a" : s.S.toFixed(1)}`;
      x.el = labelOf(s.known ? "known" : r === 0 ? "hot" : "", s.known ? `#${r + 1} ${s.id} · in a known ${s.known}, routine traffic first` : `#${r + 1} ${s.id} · worth checking · ${what}`);
    });
    const first = shownSites()[0];
    alertP.hidden = !first;
    if (first) alertP.innerHTML = `<strong>Site #1 · ${esc(first.s.id)}</strong>${esc(first.s.reasons[0] ?? "")} Worth checking${first.s.known ? `; it lies in a known ${esc(first.s.known)}, so routine traffic is the first thing to rule out` : ""}.`;
  }

  // ---------- events: a marker that stays, and a ping when it arrives ----------
  const DAYS = D.window.days, LOOP = reduce ? 80 : 34; // seconds per replay of the window
  const markGeo = new THREE.CircleGeometry(0.35, 16); markGeo.rotateX(-Math.PI / 2);
  const marks = new THREE.InstancedMesh(markGeo, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, depthWrite: false }), Math.max(1, D.events.length));
  marks.count = D.events.length; scene.add(marks);
  const ringGeo = new THREE.RingGeometry(0.55, 0.75, 32);
  const events = D.events.map((e, i) => {
    const pos = new THREE.Vector3(toX(e.x), e.type === "slowdown" ? 0.25 : 0.3, toZ(e.y));
    const m = new THREE.Mesh(ringGeo, mat(e.type === "slowdown" ? "--s3-slow" : ACT_TOKEN[e.activity], { opacity: 0 }));
    m.rotation.x = -Math.PI / 2; m.position.copy(pos); m.visible = false; scene.add(m);
    return { e, m, pos, i, lens: LENS_OF[e.activity] };
  });
  paint("--s3-act-dropoff", () => { const c = new THREE.Color(); for (const ev of events) { c.set(tok(ACT_TOKEN[ev.e.activity])); marks.setColorAt(ev.i, c); } if (marks.instanceColor) marks.instanceColor.needsUpdate = true; });
  const inLensEv = ev => lens === "both" || !ev.lens || ev.lens === lens;

  // ---------- links: site -> small boat after a slowdown ----------
  const links = D.links.map(L => {
    const a = new THREE.Vector3(toX(L.from[0]), 0.3, toZ(L.from[1])), b = new THREE.Vector3(toX(L.to[0]), 0.3, toZ(L.to[1]));
    const mid = a.clone().add(b).multiplyScalar(0.5); mid.y = 2.5 + a.distanceTo(b) * 0.9;
    const g = new THREE.BufferGeometry().setFromPoints(new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(40)); g.setDrawRange(0, 0);
    const line = new THREE.Line(g, lineMat("--s3-act-dropoff", { opacity: 0 }));
    scene.add(line); return { t: L.t, line, g };
  });

  // ---------- satellite pass: a scanning curtain ----------
  const curtain = (() => {
    const m = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { uO: { value: 0 }, uC: { value: new THREE.Color() } },
      vertexShader: "varying vec2 vUv; void main(){vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}",
      fragmentShader: "varying vec2 vUv; uniform float uO; uniform vec3 uC; void main(){float e=1.0-abs(vUv.x-0.5)*2.0; float a=e*e*e*(1.0-vUv.y)*0.55*uO; gl_FragColor=vec4(uC,a*0.7);}",
    });
    paint("--s3-scan", c => m.uniforms.uC.value.set(c));
    const sheet = new THREE.Mesh(new THREE.PlaneGeometry(2.4, H + 20, 1, 20), m); sheet.rotation.x = -Math.PI / 2; sheet.position.y = 0.4;
    const beam = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 60), m); beam.position.y = 30;
    const sat = new THREE.Mesh(new THREE.OctahedronGeometry(1.1), new THREE.MeshBasicMaterial()); paint("--s3-sat", c => sat.material.color.set(c)); sat.position.y = 60;
    const grp = new THREE.Group(); grp.add(sheet, beam, sat); scene.add(grp); return { grp, m, sat };
  })();

  // ---------- patrol routes ----------
  function route(pts, y, token) {
    if (!pts || pts.length < 2) return null;
    const curve = new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(toX(x), y, toZ(z))), false, "catmullrom", 0.2);
    const P = curve.getPoints(400), g = new THREE.BufferGeometry().setFromPoints(P); g.setDrawRange(0, 0);
    const line = new THREE.Line(g, lineMat(token, { opacity: 0.95 }));
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.55, 16, 12), new THREE.MeshBasicMaterial()); paint(token, c => dot.material.color.set(c));
    scene.add(line, dot); return { P, g, line, dot, air: y > 1 };
  }
  const routes = [route(D.routes.ship, 0.35, "--s3-ship"), route(D.routes.aircraft, 7, "--s3-air")].filter(Boolean);
  const drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), lineMat("--s3-air", { opacity: 0.4 }));
  scene.add(drop);

  // ---------- charts (hidden behind a toggle): snapshot series only ----------
  function bars(cv, vals, token) {
    const r = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (!w) return;
    if (cv.width !== w * r) { cv.width = w * r; cv.height = h * r; }
    const c = cv.getContext("2d"); c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h);
    const mx = Math.max(1e-9, ...vals.filter(v => v != null)), bw = (w - 8) / Math.max(1, vals.length);
    c.fillStyle = tok(token);
    vals.forEach((v, i) => { if (v == null) return; const bh = (h - 10) * v / mx; c.fillRect(4 + i * bw, h - 4 - bh, Math.max(1, bw - 1), bh); });
    c.fillStyle = tok("--md-on-surface-variant"); c.font = "11px " + tok("--font");
    c.fillText(`max ${mx.toFixed(mx < 10 ? 2 : 0)}`, w - 56, 12);
  }
  const daily = snap.cells.daily || [];
  const topSite = (snap.sites || []).find(s => s.lens !== "fisheries");
  const series = { passes: daily.map(d => d.passes), unusual_cells: daily.map(d => d.unusual_cells), links: (topSite?.links || []).map(l => l.weight) };
  const drawCharts = () => charts.forEach(({ cv, key }) => bars(cv, series[key], key === "links" ? "--s3-site" : "--s3-col-hi"));

  // ---------- phases and controls ----------
  let phase = 0, phaseT = 0, paused = false, chartsOn = false;
  const PHASE_S = reduce ? 14 : 8;
  function setPhase(p) {
    phase = p; phaseT = 0;
    btns.forEach((b, i) => b.setAttribute("aria-pressed", i === p));
    phaseTxt.innerHTML = `<strong>${p + 1} · ${PHASES[p][0]}</strong>${PHASES[p][1]}`;
  }
  btns.forEach((b, i) => b.addEventListener("click", () => setPhase(i)));
  setPhase(reduce ? 2 : 0);
  bPause.onclick = () => { paused = !paused; bPause.textContent = paused ? "Play" : "Pause"; bPause.setAttribute("aria-pressed", paused); };
  bCam.onclick = () => { controls.autoRotate = !controls.autoRotate; bCam.textContent = controls.autoRotate ? "Free camera" : "Auto camera"; };
  bCharts.onclick = () => { chartsOn = !chartsOn; host.classList.toggle("charts", chartsOn); bCharts.textContent = chartsOn ? "Hide charts" : "Show charts"; bCharts.setAttribute("aria-pressed", chartsOn); if (chartsOn) drawCharts(); };
  const E = { grow: 0.15, hot: 0, sites: 0, links: 0.15, route: 0, pings: 1, scan: 1 };
  if (reduce) for (const k in E) E[k] = TARGET[k][2];

  // ---------- hover / tap card ----------
  const v3 = new THREE.Vector3();
  let pinned = null, downAt = null, simT = reduce ? DAYS - 0.001 : 0;
  const shown = ev => inLensEv(ev) && ev.e.t <= simT;
  function pick(px, py) {
    const w = host.clientWidth, h = host.clientHeight;
    let best = null, bd = 14;
    for (const ev of events) {
      if (!shown(ev)) continue;
      v3.copy(ev.pos).project(camera); if (v3.z > 1) continue;
      const d = Math.hypot((v3.x + 1) / 2 * w - px, (1 - v3.y) / 2 * h - py);
      if (d < bd) { bd = d; best = ev; }
    }
    return best;
  }
  function showCard(ev, px, py) {
    if (!ev) { card.hidden = true; return; }
    const e = ev.e, ais = e.type === "slowdown" ? " · AIS on" : e.ais ? "" : " · no AIS";
    card.innerHTML = `<strong>${TYPE[e.type] ?? e.type}${ais}</strong><div class="act">${esc(activityText(e.activity))}</div><div>${esc(e.why)}</div><div class="muted">${fmtTime(e.time)}</div>`;
    card.hidden = false;
    card.style.left = Math.min(px + 14, host.clientWidth - 300) + "px"; card.style.top = Math.max(8, py - 10) + "px";
  }
  const at = e => { const r = host.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  renderer.domElement.addEventListener("pointerdown", e => { downAt = at(e); controls.autoRotate = false; bCam.textContent = "Auto camera"; });
  renderer.domElement.addEventListener("pointermove", e => { if (pinned) return; const [x, y] = at(e); showCard(pick(x, y), x, y); });
  renderer.domElement.addEventListener("pointerleave", () => { if (!pinned) card.hidden = true; });
  renderer.domElement.addEventListener("pointerup", e => {
    const [x, y] = at(e);
    if (downAt && Math.hypot(x - downAt[0], y - downAt[1]) > 6) return; // a drag, not a tap
    pinned = pick(x, y); showCard(pinned, x, y);
  });

  // ---------- theme and lens ----------
  const recolour = () => { for (const [token, set] of paints) set(tok(token)); };
  new MutationObserver(recolour).observe(document.documentElement, { attributes: true, attributeFilter: ["data-mode"] });
  function setLens(l) { lens = l; siteLabels(); if (pinned && !inLensEv(pinned)) { pinned = null; card.hidden = true; } }
  setLens(lens);

  // ---------- loop ----------
  const clock = new THREE.Clock();
  let t = 0;
  const place = (lbl, p, dy = 0) => {
    v3.copy(p).project(camera);
    lbl.style.left = ((v3.x + 1) / 2 * host.clientWidth) + "px"; lbl.style.top = ((1 - v3.y) / 2 * host.clientHeight - dy) + "px";
    return v3.z < 1;
  };
  function frame() {
    requestAnimationFrame(frame);
    if (!host.offsetParent) { clock.getDelta(); return; } // screen hidden: draw nothing
    const dt = Math.min(0.05, clock.getDelta());
    if (!paused) {
      t += dt; phaseT += dt;
      if (!reduce) simT = (simT + dt * DAYS / LOOP) % DAYS;
      if (!reduce && phaseT > PHASE_S) setPhase((phase + 1) % PHASES.length);
    }
    const k = Math.min(1, dt * 3);
    for (const key in E) E[key] = lerp(E[key], TARGET[key][phase], k);
    const p = water.pos;
    for (let i = 1; i < p.length; i += 3) if (p[i] > -40) p[i] = Math.sin(p[i - 1] * 0.35 + t * 1.4) * 0.18 + Math.cos(p[i + 1] * 0.5 + t * 1.1) * 0.14;
    water.g.attributes.position.needsUpdate = true;
    setCols(E.grow, E.hot, t);
    for (const x of sites) {
      const on = (lens === "both" || x.s.lens === lens) ? E.sites : 0;
      x.beam.material.opacity = on * (x.rank && x.rank <= 3 ? 0.42 : 0.24) * (0.8 + 0.2 * Math.sin(t * 3 + x.rank));
      x.beam.scale.y = Math.max(0.01, on);
      const rp = (t * 0.6 + x.rank * 0.13) % 1; x.ring.scale.setScalar(1 + rp * 3); x.ring.material.opacity = on * (1 - rp) * 0.8;
      if (x.el) { v3.set(x.beam.position.x, x.h * on + 0.5, x.beam.position.z); x.el.style.opacity = place(x.el, v3, (x.rank - 1) * 26) && on > 0.5 ? 1 : 0; }
    }
    alertP.style.opacity = E.sites > 0.5 && (phase === 2 || phase === 3) ? 1 : 0;
    for (const o of hexes) o.hex.scale.setScalar(1 + 0.12 * Math.sin(t * 3 + o.i));
    hexFill.opacity = 0.08 + 0.08 * E.hot;
    if (outLbl) outLbl.el.style.opacity = place(outLbl.el, outLbl.p) && E.hot > 0.5 ? 1 : 0;
    let n = 0;
    for (const ev of events) {
      const vis = shown(ev);
      dummy.position.copy(ev.pos); dummy.scale.setScalar(vis ? 1 : 0); dummy.updateMatrix(); marks.setMatrixAt(ev.i, dummy.matrix);
      if (vis) n++;
      const age = (simT - ev.e.t) * LOOP / DAYS;
      if (vis && age < 2.6) { const q = age / 2.6; ev.m.visible = true; ev.m.scale.setScalar(0.4 + q * (ev.e.type === "slowdown" ? 3.2 : 2.2)); ev.m.material.opacity = (1 - q) * E.pings; }
      else ev.m.visible = false;
    }
    marks.instanceMatrix.needsUpdate = true;
    for (const L of links) {
      const age = (simT - L.t) * LOOP / DAYS;
      if (lens !== "fisheries" && age >= 0 && age < 7) { L.g.setDrawRange(0, Math.floor(Math.min(1, age / 1.2) * 41)); L.line.material.opacity = E.links * Math.min(1, (7 - age) / 2) * 0.95; }
      else L.g.setDrawRange(0, 0);
    }
    const sp = (t % 9) / 9; curtain.grp.position.set(lerp(-W / 2 - 20, W / 2 + 20, sp), 0, 0); curtain.m.uniforms.uO.value = reduce ? 0 : E.scan; curtain.sat.rotation.y += dt * 2;
    for (const R of routes) {
      const n2 = R.P.length, q = E.route > 0.05 ? ((t * (R.air ? 0.11 : 0.06)) % 1) : 0;
      R.g.setDrawRange(0, Math.floor(n2 * Math.min(1, E.route * 1.05))); R.line.material.opacity = E.route;
      const P = R.P[Math.floor(q * (n2 - 1))]; R.dot.position.copy(P); R.dot.visible = E.route > 0.1;
      if (R.air) { const a = drop.geometry.attributes.position; a.setXYZ(0, P.x, P.y, P.z); a.setXYZ(1, P.x, 0, P.z); a.needsUpdate = true; drop.material.opacity = 0.4 * E.route; }
    }
    sDay.textContent = `T−${Math.max(0, Math.ceil(DAYS - simT - 1))}`;
    sEv.textContent = n.toLocaleString("en-IE");
    sCe.textContent = Math.round(cells.length * Math.min(1, E.grow / 0.6)).toLocaleString("en-IE");
    sSi.textContent = String(shownSites().length);
    const f = snap.meta.figures || {};
    sPl.textContent = f.ship_h == null ? "none" : `${f.ship_h.toFixed(1)} h of ${f.ship_budget_h} h`;
    if (chartsOn && (t % 1) < dt) drawCharts();
    controls.update();
    composer.render();
  }
  requestAnimationFrame(frame);
  return { setLens };
}

let api = null;
window.NP3D = { start: (host, snap, opts) => { api = start(host, snap, opts); return window.NP3D; }, setLens: l => api && api.setLens(l) };
})();
