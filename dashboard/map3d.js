// 3D map: Europe for context, all of Ireland in detail, down to single places, harbours and radar vessels.
// One continuous scene in kilometres: zoom from Europe to a harbour. Draws the snapshot and europe.json only.
// Uses the vendored three.js r128 (MapControls from OrbitControls.js). Replaces the West Cork scene (#409).
(() => {
"use strict";
const THREE = window.THREE;
const { esc, place, latlon } = window.NPU;
const LON0 = -8, LAT0 = 53.5, KX = 111.32 * Math.cos(LAT0 * Math.PI / 180), KY = 111.32;
const X = lon => (lon - LON0) * KX, Z = lat => -(lat - LAT0) * KY;
const IE = [-11.1, 51.0, -5.3, 55.6]; // Ireland detail box: Europe layers stay outside it
const inIE = (lon, lat) => lon > IE[0] && lon < IE[2] && lat > IE[1] && lat < IE[3];
const R = Math.PI / 180;
const tok = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const PAL = () => ({ bg: tok("--s3-bg"), sea: tok("--s3-sea"), land: tok("--s3-land-flat"), landEU: tok("--s3-land-eu"), edge: tok("--s3-coast"),
  col: [tok("--s3-col-lo"), tok("--s3-col-hi")], eu: [tok("--s3-col-lo"), tok("--s3-hot")],
  drop: tok("--s3-act-dropoff"), fish: tok("--s3-act-fishing"), dark: tok("--s3-act-unexplained"), ais: tok("--s3-lane"), route: tok("--s3-ship"), pier: tok("--s3-slow") });

function start(host, snap, opts = {}) {
  host.replaceChildren();
  host.classList.add("m3");
  const P = PAL();
  const sites = snap.sites.filter(s => s.lon != null), piers = (snap.piers ?? []).filter(p => p.lon != null);
  for (const s of sites) s._name ??= place(s); // export's readable names, as on the overview
  const ranked = [...sites].sort((a, b) => (b.S ?? 0) - (a.S ?? 0)); ranked.forEach((s, i) => { s._rank ??= i + 1; });
  let lens = opts.lens || "both";

  // ---------- HUD ----------
  host.innerHTML = `
    <div class="m3-stage"></div>
    <div class="m3-labels"></div>
    <div class="m3-top">
      <button type="button" class="chip m3-menu" aria-expanded="false">Views and layers</button>
      <div class="m3-go" role="group" aria-label="Jump to">${[["eu", "Europe"], ["ie", "Ireland"], ["wc", "West Cork"], ["top", "Top place"]].map(([k, l]) => `<button type="button" class="chip" data-go="${k}">${l}</button>`).join("")}<select class="m3-area" aria-label="Jump to a sea area" hidden></select></div>
      <div class="m3-tog" role="group" aria-label="Layers">${[["cols", "Ship activity"], ["eu", "Europe radar"], ["radar", "Radar vessels"], ["route", "Patrol route"]].map(([k, l]) => `<button type="button" class="chip" data-t="${k}" aria-pressed="true">${l}</button>`).join("")}</div>
    </div>
    <div class="m3-legend">
      <span><i style="background:var(--s3-act-dropoff)"></i>Drop-off watch</span><span><i style="background:var(--s3-act-fishing)"></i>Fisheries watch</span>
      <span><i style="background:var(--s3-act-unexplained)"></i>Radar, no AIS</span><span><i style="background:var(--s3-lane)"></i>Radar, AIS</span>
      <span><i class="col"></i>Column height: normal ship activity</span><span><i class="ln"></i>Patrol route</span>
    </div>
    <div class="m3-hint">Drag to pan · right-drag or two fingers to tilt and turn · scroll to zoom · click a beacon</div>
    <div class="m3-tip" hidden></div>
    <aside class="m3-card" hidden></aside>`;
  const $ = s => host.querySelector(s);
  const stage = $(".m3-stage"), labelsEl = $(".m3-labels"), tip = $(".m3-tip"), card = $(".m3-card");

  // ---------- renderer, camera, controls ----------
  const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); stage.append(renderer.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(P.bg); scene.fog = new THREE.Fog(P.bg, 2500, 9000);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 20000);
  const controls = new THREE.MapControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.screenSpacePanning = false;
  controls.minDistance = 4; controls.maxDistance = 7000; controls.maxPolarAngle = Math.PI * 0.44;
  scene.add(new THREE.HemisphereLight(P.bg, P.col[0], 0.85));
  const sun = new THREE.DirectionalLight(P.bg, 0.35); sun.position.set(-300, 600, 400); scene.add(sun);

  // ---------- sea and land ----------
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(12000, 12000), new THREE.MeshBasicMaterial({ color: P.sea }));
  sea.rotation.x = -Math.PI / 2; sea.position.y = -0.6; scene.add(sea);
  const shapeOf = ring => new THREE.Shape(ring.map(([a, b]) => new THREE.Vector2(X(a), -Z(b))));
  function landMesh(rings, depth, color) {
    const shapes = rings.filter(r => r.length > 3).map(shapeOf);
    const g = new THREE.ExtrudeGeometry(shapes, { depth, bevelEnabled: false }); g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color })); scene.add(m); // flat colour: lit land washed out to white
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(g, 30), new THREE.LineBasicMaterial({ color: P.edge })); scene.add(e);
    return [m, e];
  }
  const ieLand = (snap.basemap?.features ?? []).filter(f => f.properties?.kind === "land").flatMap(f => (f.geometry.type === "MultiPolygon" ? f.geometry.coordinates : [f.geometry.coordinates]).map(p => p[0]));
  landMesh(ieLand, 1.6, P.land);

  // ---------- Ireland: ship-activity columns on the 5 km grid ----------
  const wk = snap.cells.weeks?.[snap.meta.week] ?? [], geom = snap.cells.geometry;
  const colCells = wk.filter(c => c.observed !== false && c.normal > 0 && geom[c.cell_id]);
  // height and colour: the bin of export's legend breaks the value falls in (#441: no scaling worked out here)
  const br = snap.cells.legends?.normal?.breaks ?? [], qs = colCells.map(c => { let i = 0; while (i < br.length - 1 && c.normal > br[i]) i++; return br.length > 1 ? i / (br.length - 1) : 0; });
  const colGeo = new THREE.BoxGeometry(1, 1, 1); colGeo.translate(0, 0.5, 0);
  const cols = new THREE.InstancedMesh(colGeo, new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.8 }), Math.max(1, colCells.length));
  const dummy = new THREE.Object3D(), cA = new THREE.Color(P.col[0]), cB = new THREE.Color(P.col[1]), tmp = new THREE.Color();
  colCells.forEach((c, i) => {
    const b = geom[c.cell_id], q = qs[i], w = (b[2] - b[0]) * KX * 0.86, d = (b[3] - b[1]) * KY * 0.86;
    dummy.position.set(X((b[0] + b[2]) / 2), -0.5, Z((b[1] + b[3]) / 2)); dummy.scale.set(w, 0.3 + 8 * q * q, d); dummy.updateMatrix();
    cols.setMatrixAt(i, dummy.matrix); cols.setColorAt(i, tmp.copy(cA).lerp(cB, q));
  });
  scene.add(cols);

  // radar vessels come only from the Europe tiles: no export writes Ireland's own (#440)
  const dotGeo = new THREE.CylinderGeometry(0.45, 0.45, 0.6, 10);

  // ---------- harbours ----------
  const harbours = piers.map(p => { const m = new THREE.Mesh(new THREE.BoxGeometry(1.4, 2.2, 1.4), new THREE.MeshLambertMaterial({ color: P.pier })); m.position.set(X(p.lon), 2.7, Z(p.lat)); scene.add(m); return { p, m }; });

  // ---------- places worth checking: beacons ----------
  const beaconGeo = new THREE.CylinderGeometry(0.5, 1.6, 1, 16, 1, true); beaconGeo.translate(0, 0.5, 0);
  const headGeo = new THREE.SphereGeometry(2.2, 20, 14);
  const beacons = [];
  function makeBeacon(s, total) {
    const col = s.lens === "fisheries" ? P.fish : P.drop, h = 10 + 26 * Math.max(0, 1 - (s._rank - 1) / total);
    const beam = new THREE.Mesh(beaconGeo, new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.35, depthWrite: false })); beam.scale.set(1, h, 1);
    const head = new THREE.Mesh(headGeo, new THREE.MeshLambertMaterial({ color: col, emissive: col, emissiveIntensity: 0.25 })); head.position.y = h;
    const g = new THREE.Group(); g.position.set(X(s.lon), 0, Z(s.lat)); g.add(beam, head); scene.add(g);
    head.userData.site = s;
    const lbl = document.createElement("button"); lbl.type = "button"; lbl.className = `m3-pin ${s.lens === "fisheries" ? "t" : "o"}`;
    lbl.innerHTML = `<b>${s._rank}</b><span>${esc(s._name)}</span>`; lbl.onclick = () => select(s, true); labelsEl.append(lbl);
    const b = { s, g, head, beam, h, lbl }; beacons.push(b); return b;
  }
  ranked.forEach(s => makeBeacon(s, ranked.length));
  const harbourLbls = harbours.map(({ p }) => { const e = document.createElement("div"); e.className = "m3-hlbl"; e.textContent = p.name; labelsEl.append(e); return e; });

  // ---------- patrol route ----------
  let routeObj = null;
  function drawRoute() {
    if (routeObj) scene.remove(routeObj);
    const r = opts.planRoute?.(); if (!r || r.pts.length < 2) return;
    const pts3 = [...r.pts, r.pts[0]].map(p => new THREE.Vector3(X(p.lon), 3.5, Z(p.lat)));
    const g = new THREE.BufferGeometry().setFromPoints(pts3);
    routeObj = new THREE.Line(g, new THREE.LineDashedMaterial({ color: P.route, dashSize: 3, gapSize: 2 })); routeObj.computeLineDistances(); scene.add(routeObj);
    routeObj.visible = layer.route;
  }

  // ---------- Europe (loaded after Ireland is on screen) ----------
  const euObjs = [];
  Promise.resolve(opts.europe?.()).then(E => {
    if (!E) return;
    const rings = E.land.filter(r => !r.every(([a, b]) => inIE(a, b)));
    // Europe's coast as lines only: a filled shape of the whole continent, clipped to the box, covers the sea
    const pts = rings.flatMap(r => r.slice(1).flatMap((p, i) => [new THREE.Vector3(X(r[i][0]), 0.3, Z(r[i][1])), new THREE.Vector3(X(p[0]), 0.3, Z(p[1]))]));
    const coast = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: P.edge }));
    scene.add(coast); euObjs.push(coast);
    const cells = E.cells.filter(c => c[4] > 0 && !inIE(E.bbox[0] + (c[0] + 0.5) * E.grid, E.bbox[1] + (c[1] + 0.5) * E.grid));
    const sorted = cells.map(c => c[4]).sort((a, b) => a - b), rank = v => { let lo = 0, hi = sorted.length; while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < v) lo = m + 1; else hi = m; } return lo / sorted.length; };
    const m = new THREE.InstancedMesh(colGeo, new THREE.MeshLambertMaterial(), cells.length), a = new THREE.Color(P.eu[0]), b = new THREE.Color(P.eu[1]);
    cells.forEach((c, i) => {
      const q = rank(c[4]) ** 2.2, lon = E.bbox[0] + (c[0] + 0.5) * E.grid, lat = E.bbox[1] + (c[1] + 0.5) * E.grid;
      dummy.position.set(X(lon), -0.5, Z(lat)); dummy.scale.set(E.grid * 111.32 * Math.cos(lat * R) * 0.82, 1 + 32 * q, E.grid * KY * 0.82); dummy.updateMatrix();
      m.setMatrixAt(i, dummy.matrix); m.setColorAt(i, tmp.copy(a).lerp(b, q));
    });
    scene.add(m); euObjs.push(m); m.userData.eu = true; euCols = m; euCols.visible = layer.eu;
  }).catch(() => { /* Europe is context only */ });
  let euCols = null;
  const tiles = new Map(); let tileIndex = [];
  Promise.resolve(opts.euTiles?.index()).then(ix => {
    if (!ix) return; tileIndex = ix;
    const sel = $(".m3-area"); sel.hidden = false;
    sel.innerHTML = `<option value="">Sea areas (${ix.length})…</option>` + ix.map(t => `<option value="${esc(t.id)}">${esc(t.name)}</option>`).join("");
    sel.onchange = () => { const t = ix.find(q => q.id === sel.value); if (t) { fold(false); flyTo([X((t.bbox[0] + t.bbox[2]) / 2), 0, Z((t.bbox[1] + t.bbox[3]) / 2)], 520, 0.75); } sel.value = ""; };
  });
  function loadTile(t) {
    tiles.set(t.id, null);
    Promise.resolve(opts.euTiles.tile(t.id)).then(T => {
      if (!T) return;
      const grp = new THREE.Group(); scene.add(grp);
      const n = T.cells.length, rank = new Array(n); // a tile has no legend: height and colour follow the rank within it
      T.cells.map((c, i) => i).sort((a, b) => T.cells[a][2] - T.cells[b][2]).forEach((j, r) => { rank[j] = n > 1 ? r / (n - 1) : 0; });
      const m = new THREE.InstancedMesh(colGeo, new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.8 }), Math.max(1, T.cells.length));
      T.cells.forEach((c, i) => {
        const q = rank[i];
        dummy.position.set(X(c[0]), -0.5, Z(c[1])); dummy.scale.set(T.cell[0] * 111.32 * Math.cos(c[1] * R) * 0.86, 0.3 + 8 * q * q, T.cell[1] * KY * 0.86); dummy.updateMatrix();
        m.setMatrixAt(i, dummy.matrix); m.setColorAt(i, tmp.copy(cA).lerp(cB, q));
      });
      grp.add(m);
      const d = new THREE.InstancedMesh(dotGeo, new THREE.MeshBasicMaterial(), Math.max(1, T.radar.length));
      T.radar.forEach((p, i) => { dummy.position.set(X(p[0]), 0.3, Z(p[1])); dummy.scale.set(1.4, 1, 1.4); dummy.updateMatrix(); d.setMatrixAt(i, dummy.matrix); d.setColorAt(i, tmp.set(p[3] ? P.ais : P.dark)); });
      grp.add(d);
      const an = new THREE.InstancedMesh(new THREE.CylinderGeometry(2.2, 2.2, 0.4, 6), new THREE.MeshBasicMaterial({ color: P.pier, transparent: true, opacity: 0.5 }), Math.max(1, T.anchorages.length));
      T.anchorages.forEach((a, i) => { dummy.position.set(X(a[0]), 0.4, Z(a[1])); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); an.setMatrixAt(i, dummy.matrix); });
      grp.add(an);
      const bs = T.sites.map((s, i) => {
        s._rank = i + 1; s._area = T.name;
        s._name = latlon(s);
        const b = makeBeacon(s, T.sites.length); b.lbl.dataset.area = T.name; return b;
      });
      tiles.set(t.id, { grp, dots: d, bs, T });
    });
  }

  // ---------- camera presets ----------
  const VIEWS = {
    eu: { t: [X(8), 0, Z(48)], d: 3600, polar: 0.62 },
    ie: { t: [X(-7.9), 0, Z(53.4)], d: 640, polar: 0.72 },
    wc: { t: [X(-9.1), 0, Z(51.6)], d: 150, polar: 0.85 },
  };
  // Ireland's view backs off on a narrow screen until the whole detail box fits across it (#540)
  const IE_ASPECT = ((IE[2] - IE[0]) * KX) / ((IE[3] - IE[1]) * KY), ieDist = () => VIEWS.ie.d * Math.max(1, IE_ASPECT / camera.aspect);
  let fly = null;
  function flyTo(t, d, polar = 0.8, azim = -0.35) {
    const target = new THREE.Vector3(...t);
    const off = new THREE.Vector3(Math.sin(polar) * Math.sin(azim), Math.cos(polar), Math.sin(polar) * Math.cos(azim)).multiplyScalar(d);
    fly = { target, pos: target.clone().add(off), t0: performance.now(), from: { target: controls.target.clone(), pos: camera.position.clone() } };
  }
  const go = k => {
    if (k === "top") { const s = ranked.find(s => lens === "both" || (s.lens ?? "dropoff") === lens) ?? ranked[0]; if (s) select(s, true); return; }
    const v = VIEWS[k]; flyTo(v.t, k === "ie" ? ieDist() : v.d, v.polar);
  };
  // phones: views and layers fold behind one button (#540); picking a view folds them away again
  const top = $(".m3-top"), menu = $(".m3-menu");
  const fold = open => { top.classList.toggle("open", open); menu.setAttribute("aria-expanded", open); };
  menu.onclick = () => fold(!top.classList.contains("open"));
  host.querySelectorAll("[data-go]").forEach(b => b.onclick = () => { fold(false); go(b.dataset.go); });
  resize();
  { const v = VIEWS.ie; const tg = new THREE.Vector3(...v.t); controls.target.copy(tg); camera.position.copy(tg).add(new THREE.Vector3(Math.sin(v.polar) * Math.sin(-0.35), Math.cos(v.polar), Math.sin(v.polar) * Math.cos(-0.35)).multiplyScalar(ieDist())); }

  // ---------- layers ----------
  const layer = { cols: true, eu: true, radar: true, route: true };
  host.querySelectorAll("[data-t]").forEach(b => b.onclick = () => {
    const k = b.dataset.t; layer[k] = !layer[k]; b.setAttribute("aria-pressed", layer[k]);
    cols.visible = layer.cols; if (euCols) euCols.visible = layer.eu; if (routeObj) routeObj.visible = layer.route;
  });

  // ---------- picking ----------
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const pickAt = e => {
    const r = renderer.domElement.getBoundingClientRect(); ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const h = ray.intersectObjects(beacons.filter(b => b.g.visible).map(b => b.head))[0]; if (h) return { site: h.object.userData.site };
    if (layer.radar) {
      for (const tl of tiles.values()) if (tl?.dots.visible) { const h2 = ray.intersectObject(tl.dots)[0]; if (h2) return { pt: tl.T.radar[h2.instanceId] }; }
    }
    return null;
  };
  let down = null;
  renderer.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; fly = null; });
  renderer.domElement.addEventListener("pointerup", e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) { const h = pickAt(e); if (h?.site) select(h.site, true); } down = null; });
  renderer.domElement.addEventListener("pointermove", e => {
    if (e.buttons) { tip.hidden = true; return; }
    const h = pickAt(e), r = host.getBoundingClientRect();
    renderer.domElement.style.cursor = h ? "pointer" : "grab";
    if (!h) { tip.hidden = true; return; }
    tip.innerHTML = h.site ? `<b>#${h.site._rank} ${esc(h.site._name)}</b><br>${esc((h.site.reasons?.[0] ?? "").slice(0, 110))}` : `<b>Radar vessel ${h.pt[3] ? "with AIS" : "with no AIS"}</b><br>${h.pt[2] < 1 ? "today" : `${Math.round(h.pt[2])} day(s) ago`}`;
    tip.hidden = false; tip.style.left = `${Math.min(r.width - 290, e.clientX - r.left + 14)}px`; tip.style.top = `${e.clientY - r.top + 14}px`;
  });

  // ---------- detail card ----------
  function select(s, zoom) {
    if (zoom) flyTo([X(s.lon), 0, Z(s.lat)], 70, 0.9);
    const fish = s.lens === "fisheries";
    const obs = fish ? s.y_fish : +((s.reasons?.[0] ?? "").match(/^(\d+)/)?.[1] ?? 0), norm = fish ? 1 : +((s.reasons?.[0] ?? "").match(/against ([\d.]+)/)?.[1] ?? 0);
    const mx = Math.max(obs, norm, 1e-9);
    card.hidden = false;
    card.innerHTML = `<button type="button" class="m3-x" aria-label="Close">×</button>
      <div class="m3-kicker ${fish ? "t" : "o"}">#${s._rank} · ${fish ? "Fisheries watch" : "Drop-off watch"}${s.simulated ? " · demo" : ""}</div>
      <div class="m3-hyp">Possible: ${fish ? "dark fishing above normal" : "a pattern consistent with a drop-off"}, worth checking</div>
      <h3>${esc(s._name)}</h3>${s._area ? `<div class="muted" style="margin:-6px 0 8px;font-size:12px">${esc(s._area)}</div>` : ""}
      <div class="m3-bars"><div><span>${fish ? "This week" : "Seen"}</span><i style="width:${100 * obs / mx}%" class="${fish ? "t" : "o"}"></i><b>${fish ? `${Number(obs).toFixed(1)}×` : obs}</b></div>
        <div><span>Normal</span><i style="width:${100 * norm / mx}%" class="n"></i><b>${fish ? "1×" : norm}</b></div></div>
      <p>${esc(s.reasons?.[0] ?? "")}</p>
      <div class="m3-acts">${s._area ? '<span class="muted" style="font-size:12px">Patrol planning covers Ireland only.</span>' : `<button type="button" class="filled-btn m3-plan">${opts.planHas?.(s) ? "✓ In the patrol plan" : "+ Add to patrol plan"}</button><button type="button" class="tonal-btn m3-open">Open in the overview</button>`}</div>`;
    card.querySelector(".m3-x").onclick = () => { card.hidden = true; };
    if (!s._area) {
      card.querySelector(".m3-plan").onclick = () => { opts.planToggle?.(s); drawRoute(); select(s, false); };
      card.querySelector(".m3-open").onclick = () => opts.open?.(s);
    }
  }

  // ---------- lens ----------
  function setLens(l) { lens = l; for (const b of beacons) { const on = l === "both" || (b.s.lens ?? "dropoff") === l; b.g.visible = on; b.lbl.hidden = !on; } }
  setLens(lens);

  // ---------- loop ----------
  function resize() { const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe(host); drawRoute();
  const v3 = new THREE.Vector3(), clock = new THREE.Clock();
  function placeLabel(el, pos, show) {
    if (!show) { el.style.display = "none"; return null; }
    v3.copy(pos).project(camera);
    const x = (v3.x + 1) / 2 * host.clientWidth, y = (1 - v3.y) / 2 * host.clientHeight;
    if (v3.z > 1 || x < 0 || y < 0 || x > host.clientWidth || y > host.clientHeight) { el.style.display = "none"; return null; }
    el.style.display = ""; el.style.left = `${x}px`; el.style.top = `${y}px`; // no transform: it would give each label its own stacking layer
    return [x, y];
  }
  (function frame() {
    requestAnimationFrame(frame);
    if (!host.offsetParent) return;
    const t = clock.getElapsedTime();
    if (fly) {
      const q = Math.min(1, (performance.now() - fly.t0) / 1100), e = q < 0.5 ? 4 * q * q * q : 1 - ((2 - 2 * q) ** 3) / 2;
      controls.target.lerpVectors(fly.from.target, fly.target, e); camera.position.lerpVectors(fly.from.pos, fly.pos, e);
      if (q >= 1) fly = null;
    }
    controls.update();
    const dist = camera.position.distanceTo(controls.target);
    // level of detail: Europe columns fade in when far, place names and harbours appear when close
    if (euCols) euCols.visible = layer.eu && dist > 1100; // Europe appears once you zoom out past Ireland
    if (dist < 1100 && tileIndex.length && opts.euTiles) {
      const lon = controls.target.x / KX + LON0, lat = -controls.target.z / KY + LAT0;
      for (const t of tileIndex) if (!tiles.has(t.id) && lon >= t.bbox[0] - 2 && lon < t.bbox[2] + 2 && lat >= t.bbox[1] - 1.5 && lat < t.bbox[3] + 1.5) loadTile(t);
    }
    for (const tl of tiles.values()) if (tl) { tl.grp.visible = dist < 1100; tl.dots.visible = layer.radar && dist < 900; tl.grp.children[0].visible = layer.cols; tl.grp.children[0].material.opacity = dist < 320 ? 0.28 : 0.8; for (const b of tl.bs) { b.g.visible = dist < 1100 && (lens !== "fisheries"); } }
    cols.material.opacity = dist < 320 ? 0.28 : 0.8; // columns fade close up so places and vessels stay visible
    for (const b of beacons) {
      b.beam.material.opacity = 0.25 + 0.15 * Math.sin(t * 2 + b.s._rank);
      const s = Math.max(0.12, Math.min(12, dist / 260)); // about the same size on screen at every zoom
      b.head.scale.setScalar(s); b.head.position.y = b.h * Math.max(0.35, Math.min(2, s)); b.beam.scale.set(Math.max(0.15, Math.min(3, s)), b.head.position.y, Math.max(0.15, Math.min(3, s)));
      v3.set(b.g.position.x, b.head.position.y + 3 * s, b.g.position.z);
      b.at = placeLabel(b.lbl, v3, b.g.visible && dist < 2000);
      b.lbl.classList.toggle("named", dist < 260);
    }
    // labels (#541): higher ranks keep their spot; a clashing name shortens to its number, and a number that
    // still clashes stacks above the ones taken, with a leader line down to its beacon
    const shown = beacons.filter(b => b.at), size = shown.map(b => [b.lbl.offsetWidth, b.lbl.offsetHeight, b.lbl.firstChild.offsetWidth + 4]);
    const taken = [], hits = (l, t, w, h) => taken.filter(q => l < q[0] + q[2] && q[0] < l + w && t < q[1] + q[3] && q[1] < t + h);
    shown.forEach((b, i) => {
      let [w, h, wNum] = size[i];
      const l = b.at[0] - wNum / 2, y0 = b.at[1] - h / 2; // the pin's CSS margin centres its number on the anchor
      let ty = y0;
      if (b.lbl.classList.contains("named") && hits(l, ty, w, h).length) { b.lbl.classList.remove("named"); w = wNum; }
      for (let c = hits(l, ty, w, h); c.length; c = hits(l, ty, w, h)) ty = Math.min(...c.map(q => q[1])) - h - 2;
      taken.push([l, ty, w, h]);
      b.lbl.style.top = `${b.at[1] - (y0 - ty)}px`;
      b.lbl.style.setProperty("--lead", `${y0 - ty}px`);
      b.lbl.classList.toggle("lifted", ty < y0);
    });
    harbours.forEach((h, i) => { h.m.visible = dist < 700; placeLabel(harbourLbls[i], h.m.position, dist < 180); });
    renderer.render(scene, camera);
  })();
  return { setLens, refresh: drawRoute };
}
window.NP3D = { start };
})();
