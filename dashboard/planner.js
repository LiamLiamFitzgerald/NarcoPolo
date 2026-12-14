// Interactive patrol planner: starts from the planner's suggested route (snap.plan) and lets the crew change it.
// Leg times are patrol's own (meta.planner, #441): ship hours by sea, aircraft in a straight line, at the
// config speeds. This file only adds them up for the order the crew picks; nothing is sent anywhere.
// The plan is kept in this browser only (localStorage), per asset.
(() => {
"use strict";
const { esc, pad, place } = window.NPU;
const ASSET = { ship: { label: "Ship", by: "by sea" }, aircraft: { label: "Aircraft", by: "straight line" } };
const fmtT = d => (isNaN(d) ? "–" : `${["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d.getUTCDay()]} ${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`);
const fmtH = h => (Number.isFinite(h) ? `${h.toFixed(1)} h` : "no sea route");
const store = { get: k => { try { return JSON.parse(localStorage.getItem(k)); } catch (e) { return null; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage off: plan lives for this visit */ } } };
const skey = (product, a, snap) => `np_plan2_${product}_${a}_${snap.meta.T}`; // v2 (#441): bases carry their matrix key

const STATES = {}; // one planner per product: sec (drop-off watch) and fish (fisheries)
let S = null; // the planner on screen
const key = s => `${s.lens ?? "dropoff"}:${s.id}`;

const LENS_OF = { sec: "dropoff", fish: "fisheries" };
function init(snap, product = "sec") {
  const P = snap.meta.planner ?? null; // null: this snapshot has no travel hours, the route can only be shown
  const at = P ? new Map(P.keys.map((k, i) => [k, i])) : new Map();
  const sites = snap.sites.filter(s => s.lon != null && (s.lens ?? "dropoff") === LENS_OF[product] && (!P || at.has(key(s))));
  const byKey = new Map(sites.map(s => [key(s), s]));
  const assets = {};
  for (const a of Object.keys(ASSET)) {
    const st = snap.plan?.[a] ?? [], base = st[0] ?? { lon: sites[0]?.lon, lat: sites[0]?.lat, arrival_utc: new Date().toISOString() };
    const suggested = st.slice(1, -1).map(s => `${s.lens ?? "dropoff"}:${s.id}`).filter(k => byKey.has(k));
    const cfg = P?.assets?.[a] ?? {};
    const saved = P ? store.get(skey(product, a, snap)) : null;
    assets[a] = Object.assign({ base: { key: "base", lon: base.lon, lat: base.lat, name: base.stand_in ? "Base (stand-in)" : "Base" }, depart: base.arrival_utc?.slice(0, 16),
      kn: cfg.kn ?? null, budget: cfg.budget_h ?? snap.meta.figures?.[`${a}_budget_h`] ?? null, dwell: cfg.dwell_h ?? st[1]?.dwell_h ?? null, stops: suggested, suggested, plan: st }, saved ?? {});
  }
  S = { snap, sites, byKey, at, P, asset: "ship", assets, product, passes: snap.cells?.scene3d?.passes ?? null };
  if (P && product === "fish") for (const a of Object.keys(ASSET)) { // fisheries: from the quickest harbour, every area, in a short order
    const A = assets[a];
    if (!A.stops.length || A.stops.some(k => !byKey.has(k))) {
      S.asset = a;
      const first = [...sites].sort((x, y) => (y.y_fish ?? 0) - (x.y_fish ?? 0))[0];
      const p = first ? (snap.piers ?? []).filter(q => at.has(`pier:${q.id}`)).sort((x, y) => H(`pier:${x.id}`, key(first)) - H(`pier:${y.id}`, key(first)))[0] : null;
      if (p) A.base = { key: `pier:${p.id}`, lon: p.lon, lat: p.lat, name: p.name ?? p.id };
      A.stops = sites.map(key); optimise(A);
      while (A.budget && A.stops.length > 1 && !(legs(A).total <= A.budget)) A.stops.pop(); // keep what fits in the budget, in route order
      A.suggested = [...A.stops];
    }
    S.asset = "ship";
  }
  STATES[product] = S;
}
const use = (snap, product = "sec") => { if (!STATES[product] || STATES[product].snap !== snap) init(snap, product); S = STATES[product]; return S; };

// patrol's hours from node a to node b for the asset on screen; unreachable by sea is Infinity
function H(a, b) { const v = S.P.hours[S.asset][S.at.get(a)]?.[S.at.get(b)]; return v ?? Infinity; }

function legs(A) {
  const t0 = new Date(A.depart + ":00Z");
  if (!S.P) { // no travel hours in this snapshot: patrol's own times, unchanged
    const st = A.plan, out = st.slice(1, -1).map((s, i) => ({ k: `${s.lens ?? "dropoff"}:${s.id}`, s: S.byKey.get(`${s.lens ?? "dropoff"}:${s.id}`) ?? s, travel: null, arrive: new Date(s.arrival_utc), at: s.at_h, i }));
    const end = st.length ? new Date(st[st.length - 1].arrival_utc) : t0;
    return { out, total: st.length ? st[st.length - 1].at_h : 0, end, t0 };
  }
  const out = []; let t = 0, cur = A.base.key;
  for (const k of A.stops) {
    const s = S.byKey.get(k); if (!s) continue;
    const h = H(cur, k); t += h;
    out.push({ k, s, travel: h, arrive: new Date(t0.getTime() + t * 3600e3), at: t });
    t += A.dwell; cur = k;
  }
  const total = t + H(cur, A.base.key);
  return { out, total, end: new Date(t0.getTime() + total * 3600e3), t0 };
}

// radar passes as Date windows (one hour each), when the snapshot carries them
function passWindows() {
  if (!S.passes) return [];
  return S.passes.flatMap(p => p.hours.map(h => { const d = new Date(`${p.date}T${pad(h)}:00:00Z`); return [d, new Date(d.getTime() + 3600e3)]; }));
}
const nearPass = (d, W) => W.find(([a, b]) => d >= new Date(a.getTime() - 2 * 3600e3) && d <= new Date(b.getTime() + 2 * 3600e3));

function optimise(A) { // nearest neighbour from the base, then 2-opt on the closed tour, on patrol's hours
  let left = [...A.stops], cur = A.base.key, order = [];
  while (left.length) { left.sort((a, b) => H(cur, a) - H(cur, b)); cur = left.shift(); order.push(cur); }
  const len = o => { let s = 0, p = A.base.key; for (const k of [...o, A.base.key]) { s += H(p, k); p = k; } return s; };
  for (let improved = true, n = 0; improved && n < 50; n++) {
    improved = false;
    for (let i = 0; i < order.length - 1; i++) for (let j = i + 1; j < order.length; j++) {
      const o = [...order.slice(0, i), ...order.slice(i, j + 1).reverse(), ...order.slice(j + 1)];
      if (len(o) < len(order) - 1e-6) { order = o; improved = true; }
    }
  }
  A.stops = order;
}

function render(box, ctx) {
  const A = S.assets[S.asset], L = legs(A), W = passWindows(), over = A.budget != null && !(L.total <= A.budget), edit = !!S.P;
  if (edit) save(S.product, S.asset, A);
  const piers = (S.snap.piers ?? []).filter(p => S.at.has(`pier:${p.id}`));
  const inPlan = new Set(A.stops);
  const cands = !edit ? [] : [...S.sites].filter(s => !inPlan.has(key(s))).sort((a, b) => (b.S ?? 0) - (a.S ?? 0)).slice(0, 20);
  const nextPass = W.find(([a]) => a > L.t0);
  box.innerHTML = `
  <div class="pl-bar">
    <div class="pl-assets" role="group" aria-label="Asset">${Object.entries(ASSET).map(([a, v]) => `<button type="button" class="chip" data-asset="${a}" aria-pressed="${a === S.asset}">${v.label}</button>`).join("")}</div>
    ${edit ? `<label>Departs (UTC)<input type="datetime-local" data-f="depart" value="${esc(A.depart)}"></label>
    <label>From<select data-f="base"><option value="">${esc(A.base.name)}</option>${piers.map((p, i) => `<option value="${i}">${esc(p.name ?? p.id)}</option>`).join("")}</select></label>
    <span class="muted">${A.kn} kn, ${ASSET[S.asset].by}</span>
    <label>Budget (h)<input type="number" min="0.5" step="0.5" data-f="budget" value="${A.budget ?? ""}"></label>
    <label>On station (h)<input type="number" min="0" step="0.1" data-f="dwell" value="${A.dwell}"></label>`
    : `<span class="muted">Patrol's suggested plan. This snapshot has no travel times between places, so the route cannot be changed here: run patrol and export again.</span>`}
  </div>
  <div class="pl-actions">
    ${edit ? `<button type="button" class="tonal-btn" data-act="opt">Best order</button>
    ${nextPass ? `<button type="button" class="tonal-btn" data-act="pass">Time it with the next radar pass</button>` : ""}
    <button type="button" class="tonal-btn" data-act="reset">Back to the suggested plan</button>` : ""}
    <button type="button" class="filled-btn" data-act="print">Print patrol sheet</button>
    <button type="button" class="tonal-btn" data-act="copy">Copy as text</button>
    <span class="pl-msg muted" aria-live="polite"></span>
  </div>
  <div class="pl-budget${over ? " over" : ""}"><div class="pl-fill" style="width:${A.budget ? Math.min(100, 100 * L.total / A.budget) : 0}%"></div>
    <span><b>${fmtH(L.total)}</b>${A.budget ? ` of ${A.budget} h` : ""} · ${window.NPU.plural(L.out.length, "stop")} · back at base ${fmtT(L.end)} UTC${over ? " · over budget or unreachable: drop a stop or press Best order" : ""}</span></div>
  <div class="pl-grid">
    <div class="pl-mapcard"><svg class="pl-map" role="img" aria-label="Route map: tap a dot to add or remove a stop"></svg>
      <p class="muted">${edit ? "Tap a dot to add or remove a stop. " : ""}Square: base. Lines join the stops; ship times follow the sea route, and the crew sets the real track.</p></div>
    <div>
      <h3>Stops, in order</h3>
      <ol class="pl-stops">${L.out.map((l, i) => {
        const s = l.s, p = W.length ? nearPass(l.arrive, W) : null;
        return `<li draggable="${edit}" data-i="${i}"><span class="pl-n">${i + 1}</span><div><b>${esc(place(s))}</b>
          <div class="muted">${fmtT(l.arrive)} UTC${l.travel == null ? "" : ` · ${fmtH(l.travel)} leg`}${A.dwell != null ? ` · ${A.dwell} h on station` : ""}${p ? ` · <span class="pl-pass">radar pass ${pad(p[0].getUTCHours())}:00</span>` : ""}</div>
          <div class="muted pl-why">${esc((s.reasons?.[0] ?? "").slice(0, 140))}</div></div>
          ${edit ? `<span class="pl-btns"><button type="button" class="icon-mini" data-up="${i}" aria-label="Move up"${i ? "" : " disabled"}>↑</button><button type="button" class="icon-mini" data-down="${i}" aria-label="Move down"${i < L.out.length - 1 ? "" : " disabled"}>↓</button><button type="button" class="icon-mini" data-del="${i}" aria-label="Remove">✕</button></span>` : ""}</li>`;
      }).join("") || '<li class="muted">No stops yet: add some from the list below or tap the map.</li>'}</ol>
      <details class="pl-add" open${edit ? "" : " hidden"}><summary>Add a stop (${cands.length} more)</summary>
        <ul>${cands.map(s => `<li><button type="button" class="icon-mini" data-add="${esc(key(s))}" aria-label="Add">+</button> <b>${esc(place(s))}</b> <span class="muted">${fmtH(H(A.base.key, key(s)))} from base</span></li>`).join("")}</ul></details>
    </div>
  </div>
  <h3>Schedule</h3>
  <div class="pl-gantt"></div>
  ${W.length ? '<p class="muted">Blue bands: radar satellite passes. On station during a pass, the radar can confirm what the crew sees.</p>' : ""}`;

  // map
  const svg = box.querySelector(".pl-map"), pts = [A.base, ...S.sites];
  const lo0 = Math.min(...pts.map(p => p.lon)), lo1 = Math.max(...pts.map(p => p.lon)), la0 = Math.min(...pts.map(p => p.lat)), la1 = Math.max(...pts.map(p => p.lat));
  const k = Math.cos(((la0 + la1) / 2) * Math.PI / 180), w = 600, padf = 0.12;
  const spanX = (lo1 - lo0) * k || 0.2, spanY = (la1 - la0) || 0.2, sc = w / (spanX * (1 + 2 * padf)), h = Math.max(260, spanY * (1 + 2 * padf) * sc);
  const X = lon => ((lon - lo0) * k + spanX * padf) * sc, Y = lat => (la1 - lat + spanY * padf) * sc + (h - spanY * (1 + 2 * padf) * sc) / 2;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const land = (S.snap.basemap?.features ?? []).filter(f => f.properties?.kind === "land").flatMap(f => (f.geometry.type === "MultiPolygon" ? f.geometry.coordinates : [f.geometry.coordinates]).map(p => p[0]));
  let html = `<rect width="${w}" height="${h}" class="pl-sea"/><path class="pl-land" d="${land.map(r => "M" + r.map(([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join("L") + "Z").join("")}"/>`;
  const route = [A.base, ...L.out.map(l => l.s), A.base];
  html += `<polyline class="pl-route" points="${route.map(p => `${X(p.lon).toFixed(1)},${Y(p.lat).toFixed(1)}`).join(" ")}"/>`;
  for (const s of S.sites) {
    const i = A.stops.indexOf(key(s));
    html += `<g class="pl-dot ${s.lens ?? "dropoff"}${i >= 0 ? " on" : ""}" data-k="${esc(key(s))}" tabindex="0" role="button" aria-label="${esc(place(s))}${i >= 0 ? `, stop ${i + 1}, tap to remove` : ", tap to add"}"><circle cx="${X(s.lon)}" cy="${Y(s.lat)}" r="${i >= 0 ? 9 : 5}"/>${i >= 0 ? `<text x="${X(s.lon)}" y="${Y(s.lat) + 3.5}">${i + 1}</text>` : ""}<title>${esc(place(s))}: ${esc((s.reasons?.[0] ?? "").slice(0, 120))}</title></g>`;
  }
  html += `<rect class="pl-base" x="${X(A.base.lon) - 6}" y="${Y(A.base.lat) - 6}" width="12" height="12"><title>${esc(A.base.name)}</title></rect>`;
  svg.innerHTML = html;

  // gantt: legs and stations on a time axis, radar passes as bands
  const g = box.querySelector(".pl-gantt"), T0 = L.t0.getTime(), T1 = Math.max(L.end.getTime() || T0, T0 + (A.budget ?? 4) * 3600e3), span = T1 - T0;
  const xp = d => `${(100 * (d - T0) / span).toFixed(2)}%`;
  let gh = W.filter(([a, b]) => b > T0 && a < T1).map(([a, b]) => `<div class="pl-pband" style="left:${xp(Math.max(a, T0))};width:${(100 * (Math.min(b, T1) - Math.max(a, T0)) / span).toFixed(2)}%" title="Radar pass ${pad(a.getUTCHours())}:00 UTC"></div>`).join("");
  let prev = T0;
  L.out.forEach((l, i) => {
    const a = l.arrive.getTime(), b = a + (A.dwell ?? 0) * 3600e3;
    gh += `<div class="pl-leg" style="left:${xp(prev)};width:${(100 * (a - prev) / span).toFixed(2)}%"></div><div class="pl-stn ${l.s.lens ?? "dropoff"}" style="left:${xp(a)};width:${Math.max(0.6, 100 * (b - a) / span).toFixed(2)}%" title="${esc(place(l.s))} ${fmtT(l.arrive)}">${i + 1}</div>`;
    prev = b;
  });
  gh += `<div class="pl-leg" style="left:${xp(prev)};width:${(100 * (L.end.getTime() - prev) / span).toFixed(2)}%"></div>`;
  if (A.budget) gh += `<div class="pl-limit" style="left:${xp(T0 + A.budget * 3600e3)}" title="Time budget"></div>`;
  const ticks = []; for (let t = Math.ceil(T0 / 3600e3) * 3600e3; t <= T1; t += 3600e3 * Math.max(1, Math.ceil(span / 3600e3 / 12))) ticks.push(t);
  g.innerHTML = `<div class="pl-track">${gh}</div><div class="pl-axis">${ticks.map(t => `<span style="left:${xp(t)}">${fmtT(new Date(t)).slice(4)}</span>`).join("")}</div>`;

  // events
  const redraw = () => render(box, ctx), msg = t => { box.querySelector(".pl-msg").textContent = t; };
  box.querySelectorAll("[data-asset]").forEach(b => b.onclick = () => { S.asset = b.dataset.asset; redraw(); });
  box.querySelector("[data-act=copy]").onclick = async () => {
    const txt = [`${ASSET[S.asset].label} patrol · departs ${fmtT(L.t0)} UTC from ${A.base.name} · ${fmtH(L.total)}${A.budget ? ` of ${A.budget} h` : ""}`,
      ...L.out.map((l, i) => `${i + 1}. ${fmtT(l.arrive)} UTC  ${place(l.s)}  (${l.s.lat.toFixed(3)} N, ${Math.abs(l.s.lon).toFixed(3)} ${l.s.lon < 0 ? "W" : "E"})${A.dwell != null ? `  ${A.dwell} h on station` : ""}`),
      `Back at base ${fmtT(L.end)} UTC. Places worth checking, not people.`].join("\n");
    try { await navigator.clipboard.writeText(txt); msg("Copied."); } catch (e) { msg("Copy not allowed here: select the stops list instead."); }
  };
  box.querySelector("[data-act=print]").onclick = () => printSheet(A, L);
  if (!edit) return;
  box.querySelectorAll("[data-f]").forEach(inp => inp.onchange = () => {
    const f = inp.dataset.f, v = inp.value;
    if (f === "depart" && v) A.depart = v.slice(0, 16);
    else if (f === "base" && v !== "") { const p = piers[+v]; A.base = { key: `pier:${p.id}`, lon: p.lon, lat: p.lat, name: p.name ?? p.id }; }
    else if (["budget", "dwell"].includes(f) && v !== "" && +v >= 0) A[f] = +v;
    redraw();
  });
  box.querySelector("[data-act=opt]").onclick = () => { optimise(A); redraw(); };
  box.querySelector("[data-act=reset]").onclick = () => { A.stops = [...A.suggested]; redraw(); };
  const bp = box.querySelector("[data-act=pass]");
  if (bp) bp.onclick = () => { // shift the departure so the first stop is on station when the next pass starts
    const first = L.out[0], target = nextPass[0].getTime() - (first ? first.at : 0) * 3600e3;
    const d = new Date(Math.max(target, Date.parse(S.snap.meta.T + "T00:00:00Z"))); A.depart = d.toISOString().slice(0, 16); redraw();
  };
  const move = (i, j) => { const s = A.stops; [s[i], s[j]] = [s[j], s[i]]; redraw(); };
  box.querySelectorAll("[data-up]").forEach(b => b.onclick = () => move(+b.dataset.up, +b.dataset.up - 1));
  box.querySelectorAll("[data-down]").forEach(b => b.onclick = () => move(+b.dataset.down, +b.dataset.down + 1));
  box.querySelectorAll("[data-del]").forEach(b => b.onclick = () => { A.stops.splice(+b.dataset.del, 1); redraw(); });
  box.querySelectorAll("[data-add]").forEach(b => b.onclick = () => { A.stops.push(b.dataset.add); redraw(); });
  box.querySelectorAll(".pl-dot").forEach(d => {
    const toggle = () => { const k = d.dataset.k, i = A.stops.indexOf(k); if (i >= 0) A.stops.splice(i, 1); else A.stops.push(k); redraw(); };
    d.onclick = toggle; d.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
  });
  let dragI = null; // drag to reorder
  box.querySelectorAll(".pl-stops li[draggable]").forEach(li => {
    li.ondragstart = () => { dragI = +li.dataset.i; li.classList.add("drag"); };
    li.ondragover = e => e.preventDefault();
    li.ondrop = e => { e.preventDefault(); const j = +li.dataset.i; if (dragI !== null && dragI !== j) { const [x] = A.stops.splice(dragI, 1); A.stops.splice(j, 0, x); } dragI = null; redraw(); };
  });
}

// A one-page patrol sheet for the crew: stops in order, times, positions, why, and boxes to tick on the water.
function printSheet(A, L) {
  const el = document.getElementById("printSheet"); if (!el) return;
  const prod = S.product === "fish" ? "Fisheries patrol sheet" : "Coastal security patrol sheet";
  const ll = s => `${Math.abs(s.lat).toFixed(4)}° ${s.lat < 0 ? "S" : "N"}, ${Math.abs(s.lon).toFixed(4)}° ${s.lon < 0 ? "W" : "E"}`;
  el.innerHTML = `<header><h1>${prod}</h1><div>${ASSET[S.asset].label} · departs ${fmtT(L.t0)} UTC from ${esc(A.base.name)} · ${window.NPU.plural(L.out.length, "stop")} · ${fmtH(L.total)}${A.budget ? ` of ${A.budget} h` : ""} · back ${fmtT(L.end)} UTC</div><div>Data as of ${esc(S.snap.meta.T)}</div></header>
    <table><thead><tr><th>#</th><th>Arrive (UTC)</th><th>Place</th><th>Why this stop</th><th>Result</th><th>Notes</th></tr></thead><tbody>
    ${L.out.map((l, i) => `<tr><td>${i + 1}</td><td>${fmtT(l.arrive)}</td><td><b>${esc(place(l.s))}</b><br>${ll(l.s)}</td><td>${esc((l.s.reasons?.[0] ?? "").slice(0, 160))}</td><td class="tick">☐ Found something<br>☐ Found nothing<br>☐ Not visited</td><td class="notes"></td></tr>`).join("")}</tbody></table>
    <footer>Places worth checking, not people. ${S.P ? `Times from patrol's travel hours at ${A.kn} kn, ${ASSET[S.asset].by}, with ${A.dwell} h on station.` : "Times from patrol's suggested plan."} Record each result in the app afterwards.</footer>`;
  document.body.classList.add("printing");
  const done = () => { document.body.classList.remove("printing"); removeEventListener("afterprint", done); };
  addEventListener("afterprint", done); setTimeout(() => print(), 50);
}

function save(product, a, A) { store.set(skey(product, a, S.snap), { base: A.base, depart: A.depart, budget: A.budget, dwell: A.dwell, stops: A.stops }); }

window.NPPLAN = {
  open(box, snap, product = "sec") { use(snap, product); render(box); },
  // from a site card: add to the ship plan (or remove it again); returns true when the site is now in the plan
  toggle(snap, site, product = site.lens === "fisheries" ? "fish" : "sec") {
    use(snap, product);
    const A = S.assets.ship, k = key(site), i = A.stops.indexOf(k);
    if (!S.P || !S.byKey.has(k)) return i >= 0; // no travel hours for it: the plan stays patrol's
    if (i >= 0) A.stops.splice(i, 1); else A.stops.push(k);
    if (S.P) save(product, "ship", A);
    return i < 0;
  },
  // the current ship plan, for the overview map and its summary figure
  route(snap, product = "sec") { use(snap, product); const A = S.assets.ship, L = legs(A); if (!S.P && !A.plan.length) return null; return { pts: [A.base, ...L.out.map(l => l.s)], total: L.total, budget: A.budget, n: L.out.length }; },
  has(snap, site, product = site.lens === "fisheries" ? "fish" : "sec") { use(snap, product); return S.assets.ship.stops.includes(key(site)); },
};
})();
