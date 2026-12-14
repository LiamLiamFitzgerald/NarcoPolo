// Browser checks for the Patrol plan screens (#500, #501, #502, #504, #519, #539) on a snapshot, at 1440x900 and 390x844.
// Needs Node and Playwright with Chromium. Usage: node dashboard/tests/check_planner.mjs <snapshot.json>. Exits 1 on any failure.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const { chromium } = createRequire(import.meta.url)("playwright");
const snap = JSON.parse(readFileSync(process.argv[2], "utf8"));
const url = "file://" + path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "index.html");
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); };
const browser = await chromium.launch();

for (const [width, height] of [[1440, 900], [390, 844]]) {
  const page = await browser.newPage({ viewport: { width, height }, reducedMotion: "reduce", timezoneId: "America/New_York", locale: "en-US" });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(s => { window.pywebview = { api: { get_snapshot: async () => s } }; window.print = () => { window.__printed = true; }; }, snap);
  await page.goto(url);
  await page.waitForSelector("#sites li:not(.skeleton)", { state: "attached" });
  await page.evaluate(() => localStorage.clear());
  const tag = `${width}px`;

  // Coastal security plan
  await page.evaluate(() => { location.hash = "plan"; });
  const P = "#planner";
  await page.waitForSelector(`${P} .pl-stops li`);

  // #500: the route fills the map, not a corner of it
  const fit = await page.evaluate(P => {
    const svg = document.querySelector(`${P} .pl-map`).getBoundingClientRect();
    const r = [...document.querySelectorAll(`${P} .pl-dot.on circle, ${P} .pl-base`)].map(e => e.getBoundingClientRect());
    const w = Math.max(...r.map(b => b.right)) - Math.min(...r.map(b => b.left)), h = Math.max(...r.map(b => b.bottom)) - Math.min(...r.map(b => b.top));
    return { share: Math.max(w / svg.width, h / svg.height), n: r.length };
  }, P);
  check(fit.n > 1 && fit.share > 0.5, `${tag}: route spans ${(100 * fit.share).toFixed(0)}% of the map (want > 50%)`);

  // #501: local time, 24-hour, UTC small; the browser's own zone (New York) is not used
  const t = await page.evaluate(P => ({
    dep: document.querySelector(`${P} [data-f=depart]`).value,
    stop: document.querySelector(`${P} .pl-stops li .muted`).textContent,
    utc: document.querySelector(`${P} .pl-stops li .pl-utc`)?.textContent ?? "",
  }), P);
  const T0 = snap.plan.ship[0].arrival_utc; // November: Dublin time equals UTC
  check(t.dep === `${T0.slice(0, 10)} ${T0.slice(11, 16)}`, `${tag}: departure shown as ${t.dep}`);
  check(/^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d\d [A-Z][a-z]{2,3} \d\d:\d\d /.test(t.stop) && !/AM|PM/.test(t.stop), `${tag}: stop time reads "${t.stop.slice(0, 30)}"`);
  check(/^\d\d:\d\d UTC$/.test(t.utc), `${tag}: UTC as secondary text, got "${t.utc}"`);
  await page.fill(`${P} [data-f=depart]`, "2026-07-01 12:00");
  await page.dispatchEvent(`${P} [data-f=depart]`, "change");
  const summer = await page.evaluate(P => [document.querySelector(`${P} [data-f=depart]`).value, document.querySelector("#pl-dep-utc").textContent], P);
  check(summer[0] === "2026-07-01 12:00" && summer[1] === "Wed 01 Jul 11:00 UTC", `${tag}: Irish summer time is UTC+1, got ${summer}`);
  await page.click(`${P} [data-act=reset]`);

  // #504: one primary action; order and timing as a two-way toggle; the rest as text buttons
  const b = await page.evaluate(P => ({
    filled: [...document.querySelectorAll(`${P} .pl-actions .filled-btn`)].map(e => e.textContent),
    group: document.querySelector(`${P} [data-act=opt]`).closest("[role=group]") === document.querySelector(`${P} [data-act=pass]`).closest("[role=group]"),
    links: [...document.querySelectorAll(`${P} .pl-actions .link-btn`)].map(e => e.dataset.act).sort().join(),
  }), P);
  check(b.filled.join() === "Print patrol sheet", `${tag}: primary buttons ${b.filled}`);
  check(b.group && b.links === "copy,reset", `${tag}: toggle grouped ${b.group}, text buttons ${b.links}`);
  if (await page.isEnabled(`${P} [data-act=pass]`)) {
    await page.click(`${P} [data-act=pass]`);
    check(await page.getAttribute(`${P} [data-act=pass]`, "aria-pressed") === "true" && await page.getAttribute(`${P} [data-act=opt]`, "aria-pressed") === "false", `${tag}: radar pass pressed`);
    await page.click(`${P} [data-act=opt]`);
    check(await page.getAttribute(`${P} [data-act=opt]`, "aria-pressed") === "true" && await page.getAttribute(`${P} [data-act=pass]`, "aria-pressed") === "false", `${tag}: best order pressed`);
    check(await page.inputValue(`${P} [data-f=depart]`) === t.dep, `${tag}: best order leaves at patrol's time`);
  }

  // #502: ratio and counts first, the method sentence behind "why?"
  const first = `${P} .pl-stops li:first-child`;
  const head = await page.textContent(`${first} .pl-why b`);
  check(/^\d+(\.\d+)?× more than usual: \d+ seen, ~\d+(\.\d+)? expected$/.test(head), `${tag}: stop reason "${head}"`);
  check(!(await page.isVisible(`${first} .pl-whyd p`)), `${tag}: method sentence hidden until "why?"`);
  const why = await page.evaluate(sel => document.querySelector(sel).getBoundingClientRect().height, `${first} .pl-whyd summary`);
  check(why >= 43.5, `${tag}: "why?" is ${why} px to tap (#519)`);
  await page.click(`${first} .pl-whyd summary`);
  check(await page.isVisible(`${first} .pl-whyd p`), `${tag}: "why?" opens the method sentence`);

  // #539: every schedule label inside its card
  const out = await page.evaluate(P => {
    const card = document.querySelector(`${P} .pl-gantt`).closest(".card").getBoundingClientRect();
    return [...document.querySelectorAll(`${P} .pl-axis span:not([hidden])`)].filter(s => { const r = s.getBoundingClientRect(); return r.left < card.left || r.right > card.right; }).map(s => s.textContent);
  }, P);
  check(!out.length, `${tag}: schedule labels outside the card: ${out}`);
  const overlap = await page.evaluate(P => {
    const r = [...document.querySelectorAll(`${P} .pl-axis span:not([hidden])`)].map(s => s.getBoundingClientRect());
    return r.length > 1 && r.slice(1).some((b, i) => b.left < r[i].right);
  }, P);
  check(!overlap, `${tag}: schedule labels overlap`);

  // printed sheet: same times as the screen
  await page.click(`${P} [data-act=print]`);
  await page.waitForFunction(() => window.__printed);
  const sheet = await page.textContent("#printSheet");
  check(sheet.includes("Europe/Dublin local time, 24-hour") && sheet.includes(t.stop.slice(0, 16)) && /\d\d:\d\d UTC/.test(sheet), `${tag}: patrol sheet times`);

  // #519: fisheries plan map dots and the "Add a stop" toggle are about 44 px to tap
  await page.evaluate(() => { location.hash = "fplan"; });
  await page.waitForSelector("#fplanner .pl-hit");
  const hit = await page.evaluate(() => ({
    dots: Math.min(...[...document.querySelectorAll("#fplanner .pl-hit")].map(e => { const r = e.getBoundingClientRect(); return Math.min(r.width, r.height); })),
    add: document.querySelector("#fplanner .pl-add summary").getBoundingClientRect().height,
  }));
  check(hit.dots >= 43.5 && hit.add >= 43.5, `${tag}: tap targets dots ${hit.dots.toFixed(1)} px, add ${hit.add.toFixed(1)} px`);
  // a tap on a drawn dot reaches a drawn dot, never a neighbour's invisible hit area
  const miss = await page.evaluate(() => {
    const map = document.querySelector("#fplanner .pl-map"); map.scrollIntoView();
    const m = map.getBoundingClientRect(), y0 = Math.max(0, m.top), y1 = Math.min(innerHeight, m.bottom); // dots drawn and on screen
    const seen = [...document.querySelectorAll("#fplanner .pl-dot")].map(g => [g, g.querySelector("circle").getBoundingClientRect()])
      .filter(([, r]) => r.y > y0 && r.bottom < y1 && r.x > m.left && r.right < m.right);
    return [seen.length, seen.filter(([, r]) => document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)?.classList.contains("pl-hit")).map(([g]) => g.dataset.k)];
  });
  check(miss[0] > 0 && !miss[1].length, `${tag}: taps on ${miss[0]} drawn dots; these reach a hit area instead: ${miss[1]}`);

  check(!errors.length, `${tag}: page errors ${errors}`);
  await page.close();
}
await browser.close();
if (failures.length) { console.error(failures.join("\n")); process.exit(1); }
console.log("planner checks passed");
