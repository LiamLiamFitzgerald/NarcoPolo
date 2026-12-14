// Operations overview: the home screen. A map you can zoom and pan (wheel, drag, pinch, double-click,
// shift-drag to zoom to an area), markers that cluster and split as you zoom, a grouped watchlist on the left
// and a detail drawer on the right. Draws only what the snapshot holds; nothing leaves the browser.
(() => {
"use strict";
const { esc, pad, place } = window.NPU;
const tok = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const R = Math.PI / 180;
const HEAT = {
  unusual: { label: "Unusual score", key: "unusual", ramp: [null, null, null, "#ffc078", "#fd7e14", "#d9480f"] },
  normal: { label: "Normal ship activity", key: "normal", ramp: ["#eef3fd", "#d0ddfa", "#a9c0f3", "#7d9ee8", "#4f7fe0", "#2f5fc4"] },
  none: { label: "No shading" },
};
// Transverse Mercator on a sphere, centred on (lon0, lat0): the family of the 5 km grid's own UTM projection, so its
// square cells come out the same size at the top and the bottom of the map (#527). Units: degrees of arc (111.32 km).
const projection = (lon0, lat0) => ({
  P: (lon, lat) => { const l = (lon - lon0) * R, f = lat * R; return [Math.atanh(Math.cos(f) * Math.sin(l)) / R, Math.atan2(Math.tan(f), Math.cos(l)) / R - lat0]; },
  inv: (x, y) => { const xr = x * R, d = (y + lat0) * R; return [lon0 + Math.atan2(Math.sinh(xr), Math.cos(d)) / R, Math.asin(Math.sin(d) / Math.cosh(xr)) / R]; },
});

function start(host, snap, api, cfg = {}) {
  const product = cfg.product ?? "sec", LENS = product === "fish" ? "fisheries" : "dropoff", FISH = product === "fish";
  const sites = snap.sites.filter(s => s.lon != null && (s.lens ?? "dropoff") === LENS);
  const piers = (snap.piers ?? []).filter(p => p.lon != null);
  // export's readable place name ("12 km E of Drogheda"), its nearest harbour, and for drop-off places export's
  // rough guess of what the place could be (#441: worked out in export, thresholds in config.yaml)
  for (const s of sites) { s._name = place(s); s._area = s.area ?? "No harbour listed"; s._kind = FISH ? undefined : s.kind; s._coast = s.coast_km; }
  const KINDS = {
    dropoff: { sym: "◆", label: "Possible drop-off at sea", why: "a ship slowed offshore, then small craft with no AIS appeared nearby" },
    inshore: { sym: "▲", label: "Possible inshore landing", why: "the same pattern close to the shore or a harbour, where a landing could follow" },
    meeting: { sym: "■", label: "Possible ship-to-ship meeting", why: "ships slow here, with fewer small craft than a drop-off would bring" },
    routine: { sym: "○", label: "Likely routine traffic", why: "inside a harbour or anchorage area: routine traffic comes first" },
  };
  let kindOn = new Set(Object.keys(KINDS));
  const ranked = [...sites].sort((a, b) => (b.S ?? 0) - (a.S ?? 0));
  ranked.forEach((s, i) => { s._rank = i + 1; });
  const week = snap.meta.week, cellsWk = (snap.cells.weeks?.[week] ?? []);
  const geom = snap.cells.geometry, legends = snap.cells.legends ?? {};
  const umin = legends.unusual?.min; // export's unusual threshold; without it the unusual shading is off
  HEAT.unusual.label = umin != null ? `Unusual score (only cells at ${umin} or above)` : "Unusual score (not in this snapshot)";
  const land = (snap.basemap?.features ?? []).filter(f => f.properties?.kind === "land").flatMap(f => (f.geometry.type === "MultiPolygon" ? f.geometry.coordinates : [f.geometry.coordinates]).map(p => p[0]));
  const passes = snap.cells?.scene3d?.passes ?? [];
  const TL = snap.cells?.timeline ?? null; let tSel = -1, tPlay = null; // -1: now (no week selected)
  let lens = "all", heat = "normal", show = { sites: true, route: true, harbours: true, reports: true }, selected = null, hoverKey = null, query = "";

  // ---------- layout ----------
  const nextPass = passes.find(p => p.hours.length);
  const nDrop = sites.filter(s => (s.lens ?? "dropoff") === "dropoff").length, nFish = sites.filter(s => s.lens === "fisheries").length;
  // small charts for the figures strip
  const areaCount = new Map(); for (const s of sites) if ((s.lens ?? "dropoff") === "dropoff") areaCount.set(s._area, (areaCount.get(s._area) ?? 0) + 1);
  const areas = [...areaCount.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3), mxA = Math.max(1, ...areas.map(a => a[1]));
  const areaBars = `<div class="kpi-hbars">${areas.map(([a, n]) => `<div><span>${esc(a)}</span><i style="width:${100 * n / mxA}%"></i><b>${n}</b></div>`).join("")}</div>`;
  const fishY = sites.filter(s => s.lens === "fisheries").map(s => +s.y_fish).sort((a, b) => b - a), mxF = Math.max(1, ...fishY);
  const fishBars = `<svg class="kpi-chart" viewBox="0 0 120 26" preserveAspectRatio="none" aria-hidden="true">${fishY.map((y, i) => `<rect x="${i * 20}" y="${26 - 24 * y / mxF}" width="16" height="${24 * y / mxF}" class="t"/>`).join("")}<line x1="0" x2="120" y1="${26 - 24 / mxF}" y2="${26 - 24 / mxF}" class="norm"/></svg>`;
  const passStrip = passes.length ? `<div class="kpi-pass">${passes.map(p => `<span title="${esc(p.date)}"><i style="left:${(p.hours[0] ?? 0) / 24 * 100}%" class="${p.hours.length ? "" : "none"}"></i><em>${esc(p.dow[0])}</em></span>`).join("")}</div>` : "";
  const reps = window.NPREP?.all().filter(r => r.product === "fish") ?? [];
  const repWeek = reps.filter(r => Date.now() - Date.parse(r.at) < 7 * 864e5).length;
  host.innerHTML = `
  <div class="ops-kpis" style="--kpis:${FISH || reps.length ? 4 : 3}">
    ${FISH ? `<button class="kpi" data-go="fisheries"><span>Areas above normal</span><b>${nFish}</b>${fishBars}<em>dark fishing activity against normal</em></button>`
      : `<button class="kpi" data-go="dropoff"><span>Places worth checking</span><b>${nDrop}</b>${areaBars}</button>`}
    ${FISH ? `<button class="kpi" data-go="freports"><span>Your reports</span><b>${reps.length}</b><em>${repWeek} this week · saved on this device</em></button>`
      : reps.length ? `<div class="kpi"><span>Fisheries reports on this device</span><b>${reps.length}</b><em>${repWeek} this week · ${reps.filter(r => r.result === "found").length} found something</em></div>` : ""}
    <div class="kpi"><span>Next radar pass</span><b>${nextPass ? `${esc(nextPass.dow)} ${pad(nextPass.hours[0])}:00` : "–"}</b>${passStrip}</div>
    <button class="kpi" data-go="${FISH ? "fplan" : "plan"}"><span>Patrol plan · ship</span><b class="kpi-plan">–</b><div class="kpi-budget"><i></i></div><em class="kpi-plan-sub">open the planner</em></button>
  </div>
  <div class="ops-main">
    <aside class="ops-list" aria-label="Watchlist">
      <div class="ops-list-head">
        <div class="ops-title">${FISH ? "Areas" : "Places"} <span class="ops-count"></span></div>
        <input type="search" class="ops-search" placeholder="Search a place or harbour" aria-label="Search the watchlist">

      </div>
      ${FISH ? "" : `<div class="ops-kinds" role="group" aria-label="Type of place">${Object.entries(KINDS).filter(([k]) => sites.some(s => s._kind === k)).map(([k, v]) => `<button type="button" class="chip" data-kind="${k}" aria-pressed="true"><span class="k-sym k-${k}">${v.sym}</span>${v.label.replace(/^(Possible|Likely) /, "").replace(/^./, c => c.toUpperCase())} <em>${sites.filter(s => s._kind === k).length}</em></button>`).join("")}</div>`}
      <div class="ops-groups"></div>
    </aside>
    <div class="ops-mapcol">
    <div class="ops-map">
      <canvas aria-label="Map. Scroll or pinch to zoom, drag to pan, double-click to zoom in, shift-drag to zoom to an area."></canvas>
      <div class="ops-zoom"><button type="button" data-z="in" aria-label="Zoom in">+</button><button type="button" data-z="out" aria-label="Zoom out">−</button><button type="button" data-z="fit" aria-label="Show everything">⤢</button></div>
      <div class="ops-layers"><button type="button" class="ops-layers-btn" aria-expanded="false">Layers</button>
        <div class="ops-layers-panel" hidden>
          <div class="ops-lh">Shading</div>${Object.entries(HEAT).map(([k, v]) => `<label><input type="radio" name="heat" value="${k}"${k === heat ? " checked" : ""}> ${v.label}</label>`).join("")}
          <div class="ops-lh">On the map</div>${[["sites", FISH ? "Areas above normal" : "Places worth checking"], ["route", "Ship patrol route"], ["harbours", "Harbours"]].map(([k, l]) => `<label><input type="checkbox" data-show="${k}" checked> ${l}</label>`).join("")}${FISH ? "" : '<label><input type="checkbox" data-show="reports" checked> Fisheries reports</label>'}
        </div></div>
      <div class="ops-scale"><i></i><span></span></div>
      <div class="ops-hint">Scroll to zoom · drag to pan · shift-drag to zoom to an area</div>
      <div class="ops-tip" hidden></div>
      <div class="ops-box" hidden></div>
    </div>
    <div class="ops-under"><div class="ops-time" hidden></div><div class="ops-legend"></div></div>
    </div>
    <aside class="ops-drawer" hidden aria-label="Selected place"></aside>
  </div>`;
  const $ = s => host.querySelector(s);
  const canvas = $(".ops-map canvas"), mapEl = $(".ops-map"), tip = $(".ops-tip"), drawer = $(".ops-drawer");

  // ---------- projection and view ----------
  const all = [...sites, ...piers];
  const ext = { lon0: Math.min(...all.map(p => p.lon)), lon1: Math.max(...all.map(p => p.lon)), lat0: Math.min(...all.map(p => p.lat)), lat1: Math.max(...all.map(p => p.lat)) };
  for (const b of Object.values(geom)) { ext.lon0 = Math.min(ext.lon0, b[0]); ext.lon1 = Math.max(ext.lon1, b[2]); ext.lat0 = Math.min(ext.lat0, b[1]); ext.lat1 = Math.max(ext.lat1, b[3]); }
  const { P, inv } = projection((ext.lon0 + ext.lon1) / 2, (ext.lat0 + ext.lat1) / 2);
  const view = { cx: 0, cy: 0, s: 100 };
  let W = 0, H = 0, dpr = 1;
  const toS = (lon, lat) => { const [x, y] = P(lon, lat); return [(x - view.cx) * view.s + W / 2, (view.cy - y) * view.s + H / 2]; };
  const fromS = (x, y) => inv((x - W / 2) / view.s + view.cx, view.cy - (y - H / 2) / view.s);
  const fit = (lo0, la0, lo1, la1, padPx = 40) => { // parallels curve in this projection: their mid points count too
    const q = [lo0, (lo0 + lo1) / 2, lo1].flatMap(lo => [P(lo, la0), P(lo, la1)]), xs = q.map(p => p[0]), ys = q.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, s: Math.min((W - 2 * padPx) / Math.max(1e-4, x1 - x0), (H - 2 * padPx) / Math.max(1e-4, y1 - y0), 4000) };
  };
  let anim = null;
  const flyTo = v => { const from = { ...view }, t0 = performance.now(); anim = t => { const q = Math.min(1, (t - t0) / 450), e = q * q * (3 - 2 * q); view.cx = from.cx + (v.cx - from.cx) * e; view.cy = from.cy + (v.cy - from.cy) * e; view.s = from.s * Math.pow(v.s / from.s, e); if (q >= 1) anim = null; }; ask(); };
  const fitAll = () => fit(ext.lon0, ext.lat0, ext.lon1, ext.lat1, 24);

  // cached paths in projected units
  const landPath = new Path2D();
  for (const r of land) { r.forEach(([a, b], i) => (i ? landPath.lineTo(...P(a, b)) : landPath.moveTo(...P(a, b)))); landPath.closePath(); }
  // each cell's corners (lon/lat box: west, south, east, north), projected once: bottom-left, bottom-right, top-right, top-left
  const quads = Object.entries(geom).map(([id, b]) => [id, [P(b[0], b[1]), P(b[2], b[1]), P(b[2], b[3]), P(b[0], b[3])]]);
  const cellsById = new Map(cellsWk.map(c => [c.cell_id, c]));
  function heatColor(c) {
    const H0 = HEAT[heat]; if (!H0.key || !c || c.observed === false) return null;
    const min = H0.key === "unusual" ? umin : null; if (H0.key === "unusual" && min == null) return null;
    const v = c[H0.key], br = legends[H0.key]?.breaks; if (v == null || !br || (min != null && v < min)) return null;
    let i = 0; while (i < br.length - 1 && v > br[i]) i++;
    return H0.ramp[Math.min(H0.ramp.length - 1, i)];
  }

  // ---------- drawing ----------
  let pending = false; const ask = () => { if (!pending) { pending = true; requestAnimationFrame(frame); } };
  let hits = []; // clickable things in screen space this frame
  function frame(t) {
    pending = false; if (anim) { anim(t); }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = tok("--ops-sea") || "#eaf1fc"; g.fillRect(0, 0, W, H);
    // world transform: projected units -> css px
    const M = [view.s, 0, 0, -view.s, W / 2 - view.cx * view.s, H / 2 + view.cy * view.s];
    g.setTransform(dpr * M[0], 0, 0, dpr * M[3], dpr * M[4], dpr * M[5]);
    g.globalAlpha = view.s > 400 ? 0.45 : 1; // shading fades when zoomed in close, so the 5 km grid doesn't dominate
    if (HEAT[heat].key && tSel < 0) for (const [id, q] of quads) {
      const col = heatColor(cellsById.get(id)); if (!col) continue;
      const o = 0.6 / view.s, d = [[-o, -o], [o, -o], [o, o], [-o, o]]; // tiny overlap: no hairline gaps
      g.fillStyle = col; g.beginPath(); q.forEach(([x, y], i) => g.lineTo(x + d[i][0], y + d[i][1])); g.fill();
    }
    g.globalAlpha = 1;
    g.fillStyle = tok("--ops-land") || "#f4f1ea"; g.fill(landPath);
    g.lineWidth = 0.8 / view.s; g.strokeStyle = tok("--ops-coast") || "#a9a395"; g.stroke(landPath);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    hits = [];
    // the selected week: unusual areas (past) or likely areas (forecast)
    if (TL && tSel >= 0) {
      const wk = TL.weeks[tSel], fc = wk.kind === "forecast", mx = Math.max(1e-9, ...wk.cells.map(c => c[2]));
      for (const c of wk.cells) {
        const [x0, y0] = toS(c[0] - TL.grid[0] / 2, c[1] + TL.grid[1] / 2), [x1, y1] = toS(c[0] + TL.grid[0] / 2, c[1] - TL.grid[1] / 2);
        if (x1 < 0 || y1 < 0 || x0 > W || y0 > H) continue;
        const a = fc ? 0.15 + 0.6 * c[2] / mx : 0.75;
        g.fillStyle = fc ? `rgba(109, 40, 217, ${a})` : "rgba(232, 89, 12, .75)"; g.fillRect(x0, y0, x1 - x0, y1 - y0);
        if (!fc || c[5] >= 1.5) { g.lineWidth = 2; g.setLineDash(fc ? [4, 3] : []); g.strokeStyle = fc ? "#4c1d95" : "#9a3412"; g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.setLineDash([]); }
        hits.push({ kind: "tc", x: (x0 + x1) / 2, y: (y0 + y1) / 2, r: Math.max(8, (x1 - x0) / 2), c, wk });
      }
    }
    // harbours
    if (show.harbours) for (const p of piers) {
      const [x, y] = toS(p.lon, p.lat); if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue;
      g.fillStyle = "#5b6b86"; g.fillRect(x - 3, y - 3, 6, 6);
      if (view.s > 160) { g.font = "500 11px system-ui, sans-serif"; g.fillStyle = "#3d4a5f"; g.fillText(p.name, x + 6, y + 4); }
    }
    // patrol route
    const plan = api.planRoute?.();
    if (show.route && plan && plan.pts.length > 1) {
      const P = [...plan.pts, plan.pts[0]].map(p => toS(p.lon, p.lat));
      g.setLineDash([7, 5]); g.lineWidth = 2.2; g.strokeStyle = "#6d28d9"; g.beginPath(); P.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); g.setLineDash([]);
      const [bx, by] = P[0]; g.fillStyle = "#6d28d9"; g.fillRect(bx - 6, by - 6, 12, 12);
    }
    // reports filed by Fisheries crews (Coastal Security only)
    if (!FISH && show.reports) for (const r of reps) {
      const [x, y] = toS(r.lon, r.lat); if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue;
      g.save(); g.translate(x, y); g.rotate(Math.PI / 4); g.fillStyle = r.result === "found" ? tok("--md-error") || "#ba1a1a" : tok("--s3-act-fishing") || "#0f8a8a"; g.fillRect(-5, -5, 10, 10); g.restore();
      hits.push({ kind: "rep", x, y, r: 8, rep: r });
    }
    // sites, clustered when they overlap
    if (show.sites) {
      const vis = visibleSites(), placed = [], boxes = [];
      for (const s of vis) {
        const [x, y] = toS(s.lon, s.lat); if (x < -30 || y < -30 || x > W + 30 || y > H + 30) continue;
        const near = placed.find(c => Math.hypot(c.x - x, c.y - y) < 26);
        if (near) { near.m.push(s); continue; }
        placed.push({ x, y, m: [s] });
      }
      placed.sort((a, b) => (a.m.includes(selected) ? 1 : 0) - (b.m.includes(selected) ? 1 : 0) || a.m[0]._rank - b.m[0]._rank);
      for (const c of placed) {
        if (c.m.length > 1) {
          // a group of places: a neutral ring with the count, so it never reads as a ranked place (#495)
          g.beginPath(); g.arc(c.x, c.y, 15, 0, 7); g.fillStyle = tok("--md-surface") || "#f5f6f8"; g.fill(); g.lineWidth = 3; g.strokeStyle = tok("--md-on-surface-variant") || "#5a6068"; g.stroke();
          g.font = "700 12px system-ui, sans-serif"; g.fillStyle = tok("--md-on-surface") || "#16181c"; g.textAlign = "center"; g.fillText(`${c.m.length}`, c.x, c.y + 4); g.textAlign = "left";
          hits.push({ kind: "scl", x: c.x, y: c.y, r: 16, m: c.m }); continue;
        }
        const s = c.m[0], fish = s.lens === "fisheries", sel = selected === s, hov = hoverKey === s;
        const col = fish ? "#0f8a8a" : s._kind === "routine" ? "#8b7fd1" : "#e8590c", r = sel ? 13 : hov ? 12 : 10;
        if (sel) { g.beginPath(); g.arc(c.x, c.y, r + 7, 0, 7); g.fillStyle = fish ? "rgba(15,138,138,.18)" : "rgba(232,89,12,.18)"; g.fill(); }
        shape(g, FISH ? "circle" : s._kind, c.x, c.y, r); g.fillStyle = col; g.fill(); g.lineWidth = 2.5; g.strokeStyle = "#fff"; g.stroke();
        g.font = "700 11px system-ui, sans-serif"; g.fillStyle = "#fff"; g.textAlign = "center"; g.fillText(String(s._rank), c.x, c.y + 4); g.textAlign = "left";
        if (view.s > 220 || sel) {
          g.font = "600 12px system-ui, sans-serif"; const tw = g.measureText(s._name).width, bx = [c.x + r + 4, c.y - 9, tw + 10, 18];
          const clash = boxes.some(q => bx[0] < q[0] + q[2] && q[0] < bx[0] + bx[2] && bx[1] < q[1] + q[3] && q[1] < bx[1] + bx[3]);
          if (!clash || sel) { boxes.push(bx); g.fillStyle = "rgba(255,255,255,.94)"; g.fillRect(...bx); g.fillStyle = "#1f2937"; g.fillText(s._name, c.x + r + 9, c.y + 4); }
        }
        hits.push({ kind: "site", x: c.x, y: c.y, r: r + 3, s });
      }
    }
    scale(); if (anim) ask();
  }
  // marker shapes: diamond = drop-off at sea, triangle = inshore landing, square = ship-to-ship, ring = routine
  function shape(g, kind, x, y, r) {
    g.beginPath();
    if (kind === "dropoff") { const q = r * 1.25; g.moveTo(x, y - q); g.lineTo(x + q, y); g.lineTo(x, y + q); g.lineTo(x - q, y); g.closePath(); }
    else if (kind === "inshore") { const q = r * 1.3; g.moveTo(x, y - q); g.lineTo(x + q, y + q * 0.75); g.lineTo(x - q, y + q * 0.75); g.closePath(); }
    else if (kind === "meeting") { const q = r * 0.95; g.rect(x - q, y - q, 2 * q, 2 * q); }
    else g.arc(x, y, r, 0, 7);
  }
  function scale() { // a round distance near 110 px: one projected unit is one degree of latitude, 111.32 km
    const d = 110 / view.s * 111.32, nice = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500].filter(c => c <= d).pop() ?? 1;
    $(".ops-scale i").style.width = `${110 * nice / d}px`; $(".ops-scale span").textContent = `${nice} km`;
  }
  function legend() {
    const H0 = HEAT[heat], br = legends[H0.key]?.breaks;
    if (TL && tSel >= 0) {
      const fc = TL.weeks[tSel].kind === "forecast";
      $(".ops-legend").innerHTML = fc ? `<div class="ops-lh">Forecast · week ${esc(TL.weeks[tSel].id.slice(6))}</div><div class="ops-key"><span><i class="tl-f"></i>Likely radar vessels with no AIS (darker: more)</span><span><i class="tl-fd"></i>Above the area's normal</span></div>`
        : `<div class="ops-lh">Week ${esc(TL.weeks[tSel].id.slice(6))}</div><div class="ops-key"><span><i class="tl-p"></i>Unusual: far more radar vessels with no AIS than normal</span><span><i class="dot o"></i>Place worth checking</span></div>`;
      return;
    }
    $(".ops-legend").innerHTML = (H0.key && br ? `<div class="ops-lh">${H0.label}</div><div class="ops-ramp"><span>low</span>${H0.ramp.slice(0, br.length).filter(Boolean).map(c => `<i style="background:${c}"></i>`).join("")}<span>high</span></div>` : "")
      + `<div class="ops-key">${FISH ? '<span><i class="dot t"></i>Area above normal</span>' : `${Object.entries(KINDS).map(([k, v]) => `<span><span class="k-sym k-${k}">${v.sym}</span>${v.label.replace(/^(Possible|Likely) /, "")}</span>`).join("")}<span><i class="dia"></i>Fisheries report</span>`}<span><i class="cl">3</i>Places close together (how many)</span><span><i class="dot r"></i>Small craft, no AIS</span><span><i class="dot g"></i>Vessel with AIS</span><span><i class="sq"></i>Harbour</span><span><i class="ln"></i>Patrol route</span></div>`;
  }

  // ---------- watchlist ----------
  function visibleSites() { return ranked.filter(s => FISH || !s._kind || kindOn.has(s._kind)).filter(s => lens === "all" || (s.lens ?? "dropoff") === lens).filter(s => !query || `${s._name} ${s._area} ${s.id}`.toLowerCase().includes(query)); }
  function list() {
    const vis = visibleSites(), groups = new Map();
    for (const s of vis) { if (!groups.has(s._area)) groups.set(s._area, []); groups.get(s._area).push(s); }
    $(".ops-count").textContent = `${vis.length}`;
    $(".ops-groups").innerHTML = [...groups.entries()].sort((a, b) => a[1][0]._rank - b[1][0]._rank).map(([area, ss]) => `
      <section class="ops-group"><button type="button" class="ops-gh" data-area="${esc(area)}"><span>Near ${esc(area)}</span><em>${ss.length}</em><span class="ops-zoomto" aria-hidden="true">⌖</span></button>
      ${ss.map(s => { const fish = s.lens === "fisheries", inPlan = api.planHas?.(s);
        return `<button type="button" class="ops-item${selected === s ? " sel" : ""}" data-id="${esc(s.lens ?? "dropoff")}:${esc(s.id)}">
          <span class="ops-rank ${fish ? "t" : "o"} ${s._kind ? `k-${s._kind}` : ""}">${s._rank}</span>
          <span class="ops-it"><b>${esc(s._name)}</b>${s._kind ? `<small class="ops-kind">${KINDS[s._kind].sym} ${KINDS[s._kind].label}</small>` : ""}${vsBar(s)}</span>
          <span class="ops-tags">${inPlan ? '<i class="pill p">in plan</i>' : ""}${window.NPREP?.forSite(s).length ? '<i class="pill d">reported</i>' : ""}</span></button>`; }).join("")}</section>`).join("") || `<p class="muted" style="padding:12px">Nothing matches.</p>`;
    host.querySelectorAll(".ops-item").forEach(b => {
      const s = sites.find(q => `${q.lens ?? "dropoff"}:${q.id}` === b.dataset.id);
      b.onclick = () => select(s, true); b.onmouseenter = () => { hoverKey = s; ask(); }; b.onmouseleave = () => { hoverKey = null; ask(); };
    });
    host.querySelectorAll(".ops-gh").forEach(b => b.onclick = () => { const ss = vis.filter(s => s._area === b.dataset.area); zoomToSites(ss); });
  }
  // seen vs normal as two thin bars (the number the reader needs is the gap, not the digits)
  function vsBar(s) {
    const fish = s.lens === "fisheries", obs = fish ? +s.y_fish : s.seen ?? 0, norm = fish ? 1 : s.normal ?? 0;
    const mx = Math.max(obs, norm, 1e-9), times = fish ? null : s.times_normal;
    return `<span class="vs"><i class="${fish ? "t" : "o"}" style="width:${100 * obs / mx}%"></i><i class="n" style="width:${100 * norm / mx}%"></i><small>${fish ? `${obs.toFixed(1)}× normal dark activity` : `${obs} seen vs ${norm} normal${times ? ` · ${times >= 10 ? Math.round(times) : times.toFixed(1)}×` : ""}`}</small></span>`;
  }
  const zoomToSites = ss => { const lo = ss.map(s => s.lon), la = ss.map(s => s.lat); const v = fit(Math.min(...lo) - 0.08, Math.min(...la) - 0.05, Math.max(...lo) + 0.08, Math.max(...la) + 0.05, 70); v.s = Math.min(v.s, 900); flyTo(v); };

  // ---------- drawer ----------
  function select(s, zoom) {
    selected = s; list(); ask();
    if (!s) { drawer.hidden = true; return; }
    if (zoom) { const v = fit(s.lon - 0.15, s.lat - 0.09, s.lon + 0.15, s.lat + 0.09, 60); v.s = Math.min(v.s, 700); flyTo(v); }
    const fish = s.lens === "fisheries", inPlan = api.planHas?.(s);
    const pierRows = (s.top_piers ?? []).map((id, i) => { const p = piers.find(q => q.id === id); return p ? `<li><span>${esc(p.name)}</span><b>${Math.round(s.top_pier_minutes?.[i] ?? 0)} min</b></li>` : ""; }).join("");
    const links = (s.links ?? []).filter(l => l.L > 0);
    const spark = links.length ? (() => { const mx = Math.max(...links.map(l => l.age_days), 30), w = 260, h = 40; return `<svg viewBox="0 0 ${w} ${h}" class="ops-spark" role="img" aria-label="When the links happened">${links.map(l => `<rect x="${(w - 4) * (1 - l.age_days / mx)}" y="${h - 4 - Math.min(h - 6, l.L * 8)}" width="4" height="${Math.min(h - 6, l.L * 8)}" rx="1"/>`).join("")}<line x1="0" x2="${w}" y1="${h - 3}" y2="${h - 3}"/></svg><div class="ops-spark-l"><span>${Math.round(mx)} days ago</span><span>now</span></div>` })() : "";
    const checks = s.checks ? Object.entries({ rare_slowdown: "A ship slowed where ships rarely slow", boats_after: "Small boats seen nearby afterwards", outside_fishing: "Outside normal fishing activity" })
      .map(([kk, l]) => `<li class="${s.checks[kk] === true ? "y" : s.checks[kk] === false ? "n" : "na"}">${l}<em>${s.checks[kk] === true ? "yes" : s.checks[kk] === false ? "no" : "not available yet"}</em></li>`).join("") : "";
    drawer.hidden = false;
    drawer.innerHTML = `
      <div class="ops-dh"><span class="ops-rank ${fish ? "t" : "o"}">${s._rank}</span><div><div class="ops-kicker">${fish ? "Dark fishing above normal" : "Consistent with a drop-off"}</div><h3>${esc(s._name)}</h3><div class="muted">${s.lat.toFixed(3)}° N ${Math.abs(s.lon).toFixed(3)}° ${s.lon < 0 ? "W" : "E"} · ${esc(s.id)}</div></div>
        <button type="button" class="ops-x" aria-label="Close">×</button></div>
      <div class="ops-big">${(() => { const obs = fish ? +s.y_fish : s.seen ?? 0, norm = fish ? 1 : s.normal ?? 0, mx = Math.max(obs, norm, fish ? +s.y_fish_hi : 0, 1e-9);
        return `<div class="bars"><div><span>${fish ? "This week" : "Seen"}</span><i class="${fish ? "t" : "o"}" style="width:${100 * obs / mx}%"></i><b>${fish ? obs.toFixed(1) + "×" : obs}</b></div><div><span>Normal</span><i class="n" style="width:${100 * norm / mx}%"></i><b>${fish ? "1×" : norm}</b></div></div><div class="ops-big-l">${fish ? `Dark fishing boats against normal · likely range ${Number(s.y_fish_lo).toFixed(1)}–${Number(s.y_fish_hi).toFixed(1)}×` : "Boats with no AIS after ship slowdowns, against the normal number"}</div>`; })()}</div>
      ${s._kind ? `<div class="ops-type"><span class="k-sym k-${s._kind}">${KINDS[s._kind].sym}</span><div><b>${KINDS[s._kind].label}</b><small>${KINDS[s._kind].why}. A rough guess from position and timing, worth checking.</small></div></div>
      <div class="muted" style="font-size:11.5px">${s._coast == null ? "" : s._coast < 1 ? "At the coast." : `${s._coast.toFixed(0)} km from the coast.`}</div>` : ""}
      <p class="ops-why">${esc(s.reasons?.[0] ?? "")}</p>
      ${checks ? `<h4>Evidence</h4><ul class="ops-checks">${checks}</ul>` : ""}
      ${spark ? `<h4>When the pattern happened</h4>${spark}` : ""}
      ${pierRows ? `<h4>Nearest harbours, by small boat</h4><ul class="ops-piers">${pierRows}</ul>` : ""}
      ${(s.reasons ?? []).slice(1).length ? `<details><summary>More detail</summary><ul class="ops-more">${s.reasons.slice(1).map(r => `<li>${esc(r)}</li>`).join("")}</ul></details>` : ""}
      ${!FISH ? (() => { const nr = window.NPREP?.near(s, 25) ?? []; return nr.length ? `<h4>Fisheries reports within 25 km</h4><ul class="ops-piers">${nr.slice(-4).reverse().map(r => `<li><span>${esc(window.NPREP.RESULT[r.result])} · ${r.at.slice(0, 10)}</span><b>${esc(r.note.slice(0, 40))}</b></li>`).join("")}</ul>` : ""; })() : ""}
      <div class="ops-actions">
        <button type="button" class="filled-btn ops-plan">${inPlan ? "✓ In the patrol plan" : "+ Add to patrol plan"}</button>
        <button type="button" class="tonal-btn ops-zoomhere">Zoom here</button>
        <button type="button" class="tonal-btn ops-open">${FISH ? "Report this stop" : "Record a check"}</button>
      </div>
      <div class="ops-report"></div>`;
    drawer.querySelector(".ops-x").onclick = () => select(null);
    drawer.querySelector(".ops-plan").onclick = () => { api.planToggle?.(s); select(s, false); kpiPlan(); };
    drawer.querySelector(".ops-zoomhere").onclick = () => { const v = fit(s.lon - 0.05, s.lat - 0.03, s.lon + 0.05, s.lat + 0.03, 60); v.s = Math.min(v.s, 2500); flyTo(v); };
    drawer.querySelector(".ops-open").onclick = () => {
      const slot = drawer.querySelector(".ops-report");
      if (FISH && window.NPREP) { slot.replaceChildren(window.NPREP.form(s, "fish", () => { slot.innerHTML = '<p class="rep-ok">Saved on this device.</p>'; list(); ask(); })); slot.scrollIntoView({ block: "nearest" }); }
      else api.open?.(s);
    };
  }
  function timeline() {
    const el = $(".ops-time"); if (!TL) return; el.hidden = false;
    // bar heights: past = unusual areas that week, forecast = expected radar vessels with no AIS; each on its own scale
    const v = TL.weeks.map(w => (w.kind === "forecast" ? w.expected_dark : w.cells.length));
    const mxP = Math.max(1, ...TL.weeks.filter(w => w.kind === "past").map(w => w.cells.length)), mxF = Math.max(1, ...TL.weeks.filter(w => w.kind === "forecast").map(w => w.expected_dark));
    const mxOf = i => (TL.weeks[i].kind === "forecast" ? mxF : mxP);
    const nPast = TL.weeks.filter(w => w.kind === "past").length, scrolled = el.querySelector(".ops-weeks")?.scrollLeft;
    el.innerHTML = `<button type="button" class="ops-play" aria-label="${tPlay ? "Pause" : "Play the weeks"}">${tPlay ? "❚❚" : "▶"}</button>
      <div class="ops-weeks">${TL.weeks.map((w, i) => `${i === nPast ? '<span class="ops-now">now</span>' : ""}<button type="button" class="ops-wk ${w.kind}${i === tSel ? " on" : ""}" data-i="${i}" title="${w.kind === "forecast" ? "Forecast" : "Unusual areas"} · week ${esc(w.id.slice(6))}"><i style="height:${4 + 22 * v[i] / mxOf(i)}px"></i><span>${esc(w.id.slice(6))}</span></button>`).join("")}</div>
      <div class="ops-time-l">${tSel < 0 ? "<b>This week</b> · pick a week, or play" : TL.weeks[tSel].kind === "forecast" ? `<b>Forecast · week ${esc(TL.weeks[tSel].id.slice(6))}</b> · ${TL.weeks[tSel].cells.length} likely areas, dashed: above normal` : `<b>Week ${esc(TL.weeks[tSel].id.slice(6))}</b> · ${TL.weeks[tSel].cells.length} unusual area(s)`}${tSel >= 0 ? ' <button type="button" class="link-btn ops-tnow">Back to now</button>' : ""}</div>`;
    legend();
    // on a phone the weeks scroll sideways (#517): keep the reader's place, and start with "now" in view
    const wks = el.querySelector(".ops-weeks"); wks.scrollLeft = scrolled ?? (el.querySelector(".ops-now")?.offsetLeft ?? 0) - wks.clientWidth / 2;
    el.querySelectorAll(".ops-wk").forEach(b => b.onclick = () => { stopPlay(); tSel = +b.dataset.i === tSel ? -1 : +b.dataset.i; timeline(); ask(); });
    el.querySelector(".ops-tnow")?.addEventListener("click", () => { stopPlay(); tSel = -1; timeline(); ask(); });
    el.querySelector(".ops-play").onclick = () => {
      if (tPlay) { stopPlay(); timeline(); return; }
      tPlay = setInterval(() => { tSel = tSel + 1 >= TL.weeks.length ? 0 : tSel + 1; timeline(); ask(); }, 1100); timeline();
    };
  }
  const stopPlay = () => { if (tPlay) { clearInterval(tPlay); tPlay = null; } };
  function kpiPlan() {
    const p = api.planRoute?.(); if (!p) return;
    $(".kpi-plan").textContent = `${p.total.toFixed(1)} h`;
    $(".kpi-plan-sub").textContent = `${p.n} stops${p.budget ? ` · of ${p.budget} h budget` : ""}`;
    $(".kpi-budget i").style.width = `${p.budget ? Math.min(100, 100 * p.total / p.budget) : 0}%`; $(".kpi-budget").classList.toggle("over", !!p.budget && p.total > p.budget);
  }

  // ---------- interaction ----------
  const ptrs = new Map(); let drag = null, moved = false, boxStart = null, pinch = null;
  const local = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const zoomAt = (f, x, y) => { const [lo, la] = fromS(x, y); view.s = Math.max(20, Math.min(6000, view.s * f)); const [x2, y2] = toS(lo, la); view.cx += (x2 - x) / view.s; view.cy -= (y2 - y) / view.s; ask(); };
  canvas.addEventListener("wheel", e => { e.preventDefault(); anim = null; const [x, y] = local(e); zoomAt(Math.pow(1.0018, -e.deltaY), x, y); }, { passive: false });
  canvas.addEventListener("dblclick", e => { const [x, y] = local(e); const [cx, cy] = P(...fromS(x, y)); flyTo({ cx, cy, s: Math.min(6000, view.s * 2) }); });
  canvas.addEventListener("pointerdown", e => {
    canvas.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, local(e)); moved = false; anim = null;
    if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), s: view.s }; drag = null; return; }
    if (e.shiftKey) { boxStart = local(e); return; }
    drag = { p: local(e), cx: view.cx, cy: view.cy };
  });
  canvas.addEventListener("pointermove", e => {
    const p = local(e);
    if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, p);
    if (pinch && ptrs.size === 2) { const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); zoomAt(pinch.s * d / pinch.d / view.s, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); moved = true; return; }
    if (boxStart) { const bx = $(".ops-box"); bx.hidden = false; Object.assign(bx.style, { left: `${Math.min(p[0], boxStart[0])}px`, top: `${Math.min(p[1], boxStart[1])}px`, width: `${Math.abs(p[0] - boxStart[0])}px`, height: `${Math.abs(p[1] - boxStart[1])}px` }); moved = true; return; }
    if (drag) { const dx = p[0] - drag.p[0], dy = p[1] - drag.p[1]; if (Math.abs(dx) + Math.abs(dy) > 3) moved = true; view.cx = drag.cx - dx / view.s; view.cy = drag.cy + dy / view.s; tip.hidden = true; ask(); return; }
    hover(p);
  });
  const end = e => {
    const p = local(e); ptrs.delete(e.pointerId);
    if (ptrs.size < 2) pinch = null;
    if (boxStart) { $(".ops-box").hidden = true; if (Math.abs(p[0] - boxStart[0]) > 10 && Math.abs(p[1] - boxStart[1]) > 10) { const [a0, b0] = fromS(Math.min(p[0], boxStart[0]), Math.max(p[1], boxStart[1])), [a1, b1] = fromS(Math.max(p[0], boxStart[0]), Math.min(p[1], boxStart[1])); flyTo(fit(a0, b0, a1, b1, 10)); } boxStart = null; return; }
    if (drag && !moved) click(p);
    drag = null;
  };
  canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("pointerleave", () => { tip.hidden = true; if (hoverKey) { hoverKey = null; ask(); } });
  const ORDER = { site: 0, scl: 1, rep: 2, tc: 3 }, hitAt = ([x, y]) => hits.filter(h => Math.hypot(h.x - x, h.y - y) <= h.r).sort((a, b) => ORDER[a.kind] - ORDER[b.kind])[0];
  function click(p) {
    const h0 = hitAt(p);
    if (!h0) { return; }
    if (h0.kind === "site") select(h0.s, false);
    else if (h0.kind === "scl") zoomToSites(h0.m);
  }
  function hover(p) {
    const h0 = hitAt(p); canvas.style.cursor = h0 ? "pointer" : "grab";
    const hk = h0?.kind === "site" ? h0.s : null; if (hk !== hoverKey) { hoverKey = hk; ask(); }
    if (!h0) { tip.hidden = true; return; }
    let html = "";
    if (h0.kind === "site") html = `<b>#${h0.s._rank} ${esc(h0.s._name)}</b><br>${h0.s._kind ? `${KINDS[h0.s._kind].sym} ${KINDS[h0.s._kind].label}<br>` : ""}<em>Click for details</em>`;
    else if (h0.kind === "scl") html = `<b>${h0.m.length} places close together</b><br>${h0.m.slice(0, 4).map(s => `#${s._rank} ${esc(s._name)}`).join("<br>")}<br><em>Click to zoom in</em>`;
    else if (h0.kind === "tc") html = h0.wk.kind === "forecast"
      ? `<b>Forecast, week ${esc(h0.wk.id.slice(6))}</b><br>About ${h0.c[2].toFixed(1)} radar vessels with no AIS expected (likely ${h0.c[3]}–${h0.c[4]})<br>${h0.c[5] >= 1.5 ? `${h0.c[5]}× this area's normal` : "around this area's normal"}`
      : `<b>Unusual, week ${esc(h0.wk.id.slice(6))}</b><br>${h0.c[2]} radar vessels with no AIS against ${h0.c[3]} normal`;
    else html = `<b>Fisheries report: ${esc(window.NPREP.RESULT[h0.rep.result])}</b><br>${esc(h0.rep.name)} · ${h0.rep.at.slice(0, 10)}${h0.rep.note ? `<br>${esc(h0.rep.note.slice(0, 120))}` : ""}`;
    tip.innerHTML = html; tip.hidden = false;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = `${Math.min(W - tw - 8, p[0] + 14)}px`; tip.style.top = `${p[1] + 14 + th > H ? p[1] - th - 10 : p[1] + 14}px`;
  }
  host.querySelectorAll("[data-z]").forEach(b => b.onclick = () => { if (b.dataset.z === "fit") flyTo(fitAll()); else { const v = { ...view, s: Math.max(20, Math.min(6000, view.s * (b.dataset.z === "in" ? 1.8 : 1 / 1.8))) }; flyTo(v); } });
  const lb = $(".ops-layers-btn"), lp = $(".ops-layers-panel");
  lb.onclick = () => { lp.hidden = !lp.hidden; lb.setAttribute("aria-expanded", !lp.hidden); };
  host.querySelectorAll("input[name=heat]").forEach(r => r.onchange = () => { heat = r.value; legend(); ask(); });
  host.querySelectorAll("[data-show]").forEach(c => c.onchange = () => { show[c.dataset.show] = c.checked; ask(); });
  host.querySelectorAll("[data-lens]").forEach(b => b.onclick = () => { lens = b.dataset.lens; host.querySelectorAll("[data-lens]").forEach(x => x.setAttribute("aria-pressed", x === b)); list(); ask(); });
  host.querySelectorAll("[data-kind]").forEach(b => b.onclick = () => {
    const k = b.dataset.kind, only = kindOn.size === 1 && kindOn.has(k);
    kindOn = only ? new Set(Object.keys(KINDS)) : new Set([k]); // tap: only this type; tap again: all
    host.querySelectorAll("[data-kind]").forEach(x => x.setAttribute("aria-pressed", kindOn.has(x.dataset.kind)));
    list(); ask();
  });
  $(".ops-search").oninput = e => { query = e.target.value.trim().toLowerCase(); list(); ask(); };
  host.querySelectorAll("[data-go]").forEach(b => b.onclick = () => api.go?.(b.dataset.go));
  addEventListener("keydown", e => { if (e.key === "Escape" && !drawer.hidden && host.offsetParent) select(null); });

  function resize() {
    const r = mapEl.getBoundingClientRect(); if (!r.width) return;
    const first = !W; W = r.width; H = r.height; dpr = Math.min(2, devicePixelRatio);
    canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    if (first) Object.assign(view, fitAll());
    ask();
  }
  new ResizeObserver(resize).observe(mapEl);
  legend(); list(); kpiPlan(); timeline(); resize();
  return { project: toS, markers: () => hits.map(h => ({ kind: h.kind, x: h.x, y: h.y, n: h.m?.length ?? 1, rank: h.s?._rank })), refresh: () => { list(); kpiPlan(); ask(); }, focus: id => { const s = sites.find(q => q.id === id); if (s) select(s, true); } };
}
window.NPOPS = { start, projection };
})();
