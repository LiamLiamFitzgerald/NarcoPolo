// Patrol reports: what a crew found at each stop. Fisheries crews (free tier) file them; Coastal Security sees them
// beside its own places, so the free service feeds the government one. Kept in this browser (localStorage) for the demo;
// the "we checked" answers on drop-off site cards still go to the server as before.
(() => {
"use strict";
const KEY = "np_reports";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch (e) { return []; } };
const save = rows => { try { localStorage.setItem(KEY, JSON.stringify(rows)); } catch (e) { /* this visit only */ } };
let rows = load();
const RESULT = { found: "Found something", nothing: "Found nothing", missed: "Not visited" };
const km = (a, b) => Math.hypot((b.lon - a.lon) * 111.32 * Math.cos(((a.lat + b.lat) / 2) * Math.PI / 180), (b.lat - a.lat) * 111.32);

function add(site, result, note, product) {
  rows.push({ site: site.id, lens: site.lens ?? "dropoff", name: site._name ?? site.id, lat: site.lat, lon: site.lon, result, note: note ?? "", product, at: new Date().toISOString() });
  save(rows);
}
const forSite = s => rows.filter(r => r.site === s.id && r.lens === (s.lens ?? "dropoff"));
const near = (p, radius = 25, product = "fish") => rows.filter(r => r.product === product && km(p, r) <= radius);

// a small form: three choices and a note; calls back after saving
function form(site, product, onSaved) {
  const box = document.createElement("div"); box.className = "rep-form";
  const last = forSite(site).slice(-1)[0];
  box.innerHTML = `<div class="rep-h">Report this stop${last ? ` <span class="muted">· last: ${esc(RESULT[last.result])}, ${last.at.slice(0, 10)}</span>` : ""}</div>
    <div class="rep-choices">${Object.entries(RESULT).map(([k, l]) => `<button type="button" class="chip" data-r="${k}" aria-pressed="false">${l}</button>`).join("")}</div>
    <textarea rows="2" placeholder="Notes (optional): what you saw, vessel type, gear. No names or registration numbers."></textarea>
    <button type="button" class="filled-btn" disabled>Save report</button>`;
  let pick = null;
  box.querySelectorAll("[data-r]").forEach(b => b.onclick = () => { pick = b.dataset.r; box.querySelectorAll("[data-r]").forEach(x => x.setAttribute("aria-pressed", x === b)); box.querySelector(".filled-btn").disabled = false; });
  box.querySelector(".filled-btn").onclick = () => { add(site, pick, box.querySelector("textarea").value.trim(), product); onSaved?.(); };
  return box;
}

// the Reports screen of the Fisheries app: what was filed, and that it is shared with Coastal Security
function screen(host) {
  rows = load();
  const mine = rows.filter(r => r.product === "fish").slice().reverse();
  const by = k => mine.filter(r => r.result === k).length, n = Math.max(1, mine.length);
  host.innerHTML = `
    <div class="rep-top">
      <div class="rep-stat"><b>${mine.length}</b><span>reports filed</span></div>
      <div class="rep-split" aria-label="Results">${Object.keys(RESULT).map(k => `<i class="r-${k}" style="flex:${by(k) || 0.0001}" title="${RESULT[k]}: ${by(k)}"></i>`).join("")}</div>
      <div class="rep-legend">${Object.entries(RESULT).map(([k, l]) => `<span><i class="r-${k}"></i>${l} · ${by(k)}</span>`).join("")}</div>
      <div class="rep-share"><span class="dot-ok"></span>Shared with Coastal Security</div>
      <button type="button" class="tonal-btn rep-print" ${mine.length ? "" : "disabled"}>Print log</button>
    </div>
    ${mine.length ? `<table class="rep-table"><thead><tr><th>Date</th><th>Place</th><th>Result</th><th>Notes</th></tr></thead><tbody>
      ${mine.map(r => `<tr><td>${r.at.slice(0, 16).replace("T", " ")}</td><td>${esc(r.name)}</td><td><span class="rep-pill r-${r.result}">${RESULT[r.result]}</span></td><td>${esc(r.note)}</td></tr>`).join("")}</tbody></table>`
      : `<div class="rep-empty">No reports yet. After a patrol, open an area on the map and choose Report this stop.</div>`}`;
  void n;
  host.querySelector(".rep-print").onclick = () => {
    const el = document.getElementById("printSheet");
    el.innerHTML = `<header><h1>Fisheries patrol log</h1><div>${mine.length} report(s)</div></header><table><thead><tr><th>Date (UTC)</th><th>Place</th><th>Position</th><th>Result</th><th>Notes</th></tr></thead><tbody>${mine.map(r => `<tr><td>${r.at.slice(0, 16).replace("T", " ")}</td><td>${esc(r.name)}</td><td>${r.lat.toFixed(4)}, ${r.lon.toFixed(4)}</td><td>${RESULT[r.result]}</td><td>${esc(r.note)}</td></tr>`).join("")}</tbody></table><footer>Places, not people.</footer>`;
    document.body.classList.add("printing");
    const done = () => { document.body.classList.remove("printing"); removeEventListener("afterprint", done); };
    addEventListener("afterprint", done); setTimeout(() => print(), 50);
  };
}

window.NPREP = { add, forSite, near, form, screen, all: () => (rows = load()), RESULT };
})();
