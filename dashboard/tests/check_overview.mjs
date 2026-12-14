// Layout checks for the two Overview screens (ops.js) at 1440x900 and 390x844, on a snapshot:
// #495 group markers are not drawn as ranked places, #496 the key and the weeks sit under the map, #497 no empty
// chips or empty reports card, #505 one bottom bar on a phone, #506 the badge and card text are not cut, #507 the
// scale bar clears the zoom buttons, #517 every week can be reached, #518 every listed place is on the map,
// #519 week bars have 44 px tap targets. Needs Node and Playwright with Chromium.
// Usage: node dashboard/tests/check_overview.mjs <snapshot.json>. Exits 1 on any failure.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const snap = JSON.parse(readFileSync(process.argv[2], "utf8"));
const url = "file://" + path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "index.html");
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); };
const overlap = (a, b) => a && b && a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;

const browser = await chromium.launch();
async function open(screen, viewport, reports = []) {
  const page = await browser.newPage({ viewport, reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(([s, r]) => { window.pywebview = { api: { get_snapshot: async () => s } }; localStorage.setItem("np_reports", JSON.stringify(r)); }, [snap, reports]);
  await page.goto(`${url}#${screen}`);
  await page.waitForFunction(p => typeof opsViews !== "undefined" && opsViews[p]?.view && document.querySelector(`#${p === "fish" ? "fishBox" : "opsBox"} .ops-wk`), screen === "fish" ? "fish" : "sec");
  await page.waitForTimeout(300); // first frames drawn
  return { page, errors };
}

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  for (const screen of ["ops", "fish"]) {
    const { page, errors } = await open(screen, viewport), tag = `${screen} ${viewport.width}px`;
    const product = screen === "fish" ? "fish" : "sec", box = `#${screen === "fish" ? "fishBox" : "opsBox"}`;
    const r = await page.evaluate(([product, box]) => {
      const rect = s => { const e = document.querySelector(`${box} ${s}`); if (!e) return null; const q = e.getBoundingClientRect(); return { left: q.left, top: q.top, right: q.right, bottom: q.bottom, width: q.width, height: q.height }; };
      return { map: rect(".ops-map"), time: rect(".ops-time"), legend: rect(".ops-legend"), scale: rect(".ops-scale"), zoom: rect(".ops-zoom"), layers: rect(".ops-layers-btn"),
        chips: [...document.querySelectorAll(`${box} .ops-kinds .chip em`)].map(e => e.textContent),
        kpis: [...document.querySelectorAll(`${box} .kpi > span:first-child`)].map(e => e.textContent),
        cut: [...document.querySelectorAll(`${box} .kpi em`)].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent),
        overflow: document.documentElement.scrollWidth - innerWidth };
    }, [product, box]);
    check(!overlap(r.legend, r.map) && !overlap(r.time, r.map), `${tag}: the key or the weeks cover the map (#496)`);
    check(!overlap(r.scale, r.zoom) && !overlap(r.scale, r.layers), `${tag}: the scale bar overlaps a map control (#507)`);
    check(!r.chips.includes("0"), `${tag}: a filter chip with no places (#497)`);
    check(!r.kpis.includes("Fisheries reports on this device"), `${tag}: the reports card shows with no reports (#497)`);
    check(r.cut.length === 0, `${tag}: card text cut off ${JSON.stringify(r.cut)} (#506)`);
    check(r.overflow <= 0, `${tag}: the page is ${r.overflow}px wider than the screen`);

    // #495: a group of places is a neutral ring, not an orange numbered marker (sampled inside the fill, beside the count)
    const marks = await page.evaluate(p => opsViews[p].view.markers(), product);
    const groups = marks.filter(m => m.kind === "scl");
    if (screen === "ops" && viewport.width === 1440) check(groups.length > 0, `${tag}: the simulator snapshot should show a group of places`);
    for (const m of groups) {
      const [cr, cg, cb] = await page.evaluate(([box, x, y]) => { const c = document.querySelector(`${box} .ops-map canvas`), d = c.width / c.clientWidth; return [...c.getContext("2d").getImageData(Math.round((x + 10) * d), Math.round(y * d), 1, 1).data]; }, [box, m.x, m.y]);
      check(Math.max(cr, cg, cb) - Math.min(cr, cg, cb) < 40, `${tag}: group of ${m.n} drawn in colour rgb(${cr},${cg},${cb}), like a ranked place (#495)`);
    }

    // #518: every listed place is on the map at the first view, not under a control, the footer or a bar
    await page.evaluate(box => document.querySelector(`${box} .ops-map`).scrollIntoView({ block: "center" }), box);
    const lens = screen === "fish" ? "fisheries" : "dropoff";
    const sites = snap.sites.filter(s => s.lon != null && (s.lens ?? "dropoff") === lens);
    const hidden = await page.evaluate(([product, box, sites]) => {
      const c = document.querySelector(`${box} .ops-map canvas`), q = c.getBoundingClientRect();
      return sites.filter(s => { const [x, y] = opsViews[product].view.project(s.lon, s.lat); return document.elementFromPoint(q.left + x, q.top + y) !== c; }).map(s => s.place ?? s.id);
    }, [product, box, sites]);
    check(hidden.length === 0, `${tag}: listed places hidden at the first view: ${hidden.join("; ")} (#518)`);

    // #517 and #519: every week can be scrolled to and tapped; each is a 44 px target around the same 14 px bar
    const weeks = await page.locator(`${box} .ops-wk`).count();
    for (let i = 0; i < weeks; i++) {
      const wk = page.locator(`${box} .ops-wk`).nth(i);
      await wk.scrollIntoViewIfNeeded();
      const b = await wk.boundingBox(), bar = await wk.locator("i").boundingBox();
      // scrolled into view only by a box a reader can scroll (overflow auto or scroll), not by one that clips
      const stuck = await wk.evaluate(e => { let n = e.parentElement; while (n && n !== document.body) { if (n.scrollLeft > 0 && !/auto|scroll/.test(getComputedStyle(n).overflowX)) return true; n = n.parentElement; } return false; });
      check(!stuck && b.x >= 0 && b.x + b.width <= viewport.width, `${tag}: week ${i} cannot be scrolled onto the screen (#517)`);
      check(b.width >= 44 && b.height >= 44, `${tag}: week ${i} tap target ${Math.round(b.width)}x${Math.round(b.height)} px (#519)`);
      check(Math.round(bar.width) === 14, `${tag}: week ${i} bar drawn ${bar.width} px wide, was 14 (#519)`);
    }
    await page.locator(`${box} .ops-wk`).last().click();
    check(await page.locator(`${box} .ops-wk.on`).count() === 1, `${tag}: tapping the last week does not select it (#517)`);

    if (viewport.width < 600) {
      const bar = await page.evaluate(() => { const r = e => document.querySelector(e).getBoundingClientRect(); return { side: r(".side").height, sw: r(".prod-switch").top, nav: r(".nav-group:not([hidden])").top, banner: r("#banner").height, appbar: r(".appbar").height }; });
      check(bar.side < 64, `${tag}: the bottom bars are ${Math.round(bar.side)} px tall, two rows (#505)`);
      check(bar.banner < 40, `${tag}: the header badge wraps to ${Math.round(bar.banner)} px (#506)`);
    }
    check(errors.length === 0, `${tag}: page errors ${JSON.stringify(errors)}`);
    await page.close();
  }
}

// #497: the reports card comes back once there is a report on this device
{
  const at = new Date().toISOString(), s = snap.sites.find(q => q.lens === "fisheries");
  const { page } = await open("ops", { width: 1440, height: 900 }, [{ id: "r1", product: "fish", site: s.id, name: s.place ?? s.id, lat: s.lat, lon: s.lon, at, result: "found", note: "" }]);
  check(await page.locator("#opsBox .kpi", { hasText: "Fisheries reports on this device" }).count() === 1, "ops: the reports card is missing with a report on this device (#497)");
  await page.close();
}

await browser.close();
if (failures.length) { console.error(failures.join("\n")); process.exit(1); }
console.log("overview checks passed");
