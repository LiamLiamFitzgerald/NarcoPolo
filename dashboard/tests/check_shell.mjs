// Page shell and wording checks (#499, #516, #520, #521, #522, #523, #524, #526). Needs Node and Playwright with Chromium.
// Usage: node dashboard/tests/check_shell.mjs <snapshot.json>. Prints each failure and exits 1 on any.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const base = JSON.parse(readFileSync(process.argv[2], "utf8"));
const pageUrl = "file://" + path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "index.html");
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); };
const browser = await chromium.launch();

async function open(snap, hash = "this-week", viewport = { width: 1440, height: 900 }) {
  const page = await browser.newPage({ viewport, reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(s => { window.pywebview = { api: { get_snapshot: async () => s } }; localStorage.clear(); }, snap);
  await page.goto(`${pageUrl}#${hash}`);
  await page.waitForSelector("#sites li:not(.skeleton)", { state: "attached" });
  await page.waitForTimeout(300);
  return { page, errors };
}
const show = async (page, name) => {
  await page.evaluate(n => { location.hash = n; }, name);
  await page.waitForFunction(n => !document.querySelector(`.screen[data-screen="${n}"]`)?.hidden, name);
  await page.waitForTimeout(300);
};
const openAll = page => page.evaluate(() => document.querySelectorAll("details").forEach(d => { d.open = true; }));

// #524, #499: one data label; the header is neutral unless the data is older than meta.stale_after_days
{
  const snap = { ...base, meta: { ...base.meta, demo: true, stale_after_days: null } };
  const { page, errors } = await open(snap);
  const label = snap.meta.data_label;
  check(await page.locator("#banner .label").count() === 1, "#524: exactly one label chip in the header");
  const text = (await page.textContent("#banner")).toLowerCase();
  check(text.split(`${label}`).length === 2 && !text.includes("· simulated") && text.includes("demo"), `#524: the label is said once: ${text}`);
  const bg = await page.evaluate(() => [getComputedStyle(document.getElementById("banner")).backgroundColor,
    getComputedStyle(document.documentElement).getPropertyValue("--md-error-container").trim()]);
  check(await page.getAttribute("#banner", "data-stale") === "false", "#499: not stale while no limit is set");
  check(!bg[0].includes("122, 74, 0"), `#499: the header is not orange by default (${bg[0]})`);
  await page.click("#about");
  check((await page.textContent("#aboutList")).includes("no age limit"), "#499: the About dialog says the out-of-date warning is off");
  check(!(await page.locator("#aboutList").innerText()).includes("(T)") && !(await page.locator("#aboutList").innerText()).includes(snap.meta.config_hash),
    "#522: the About dialog keeps T and the config hash behind Technical details");
  check(errors.length === 0, `errors: ${errors}`);
  await page.close();
}
{
  const { page } = await open({ ...base, meta: { ...base.meta, stale_after_days: 1 } }); // T is in the past, so older than one day
  check(await page.getAttribute("#banner", "data-stale") === "true", "#499: stale when T is older than the limit");
  check((await page.textContent("#banner")).includes("older than 1 day"), "#499: the warning says why, not only by colour");
  await page.close();
}

// #526: the active About the data highlight starts where the other menu highlights start
{
  const { page } = await open(base, "limits");
  await show(page, "limits");
  const foot = await page.locator('.side-foot a[aria-current="page"]').boundingBox();
  const item = await page.locator('.nav-group:not([hidden]) a[data-screen]').first().boundingBox();
  check(foot && item && Math.abs(foot.x - item.x) < 1 && Math.abs(foot.width - item.width) < 1, `#526: footer highlight at x=${foot?.x}, menu at x=${item?.x}`);
  // #516: the layer button only when the snapshot has closed areas, and About says which
  const none = !base.basemap.features.some(f => f.properties?.kind === "closed_area");
  check(await page.locator("#t-closed").isHidden() === none, "#516: closed-areas button follows the snapshot");
  const limits = await page.locator("#limitsList").innerText();
  check(!limits.includes("come next") || !limits.includes("closed-area"), "#516: no promise of closed-area maps");
  check(limits.includes(none ? "no closed or protected areas" : "dashed outlines"), "#516: About says what the map shows");
  check(!/Paolo|U ≥/.test(limits), "#522: citations and U thresholds sit behind Technical terms");
  check(await page.evaluate(() => document.querySelector("#limitsTerms summary")?.textContent.includes("Technical terms")), "#522: Technical terms toggle");
  await page.close();
}
{
  const area = { type: "Feature", properties: { kind: "closed_area", name: "test", type: "closed_area" },
    geometry: { type: "Polygon", coordinates: [[[-9, 52], [-8.9, 52], [-8.9, 52.1], [-9, 52]]] } };
  const { page } = await open({ ...base, basemap: { ...base.basemap, features: [...base.basemap.features, area] } });
  check(await page.locator("#t-closed").isVisible(), "#516: closed-areas button shown when there are areas");
  await page.close();
}

// #523: no "(s)" or "(es)" anywhere a reader looks; #520: no greyed-out Print log; #521: named toggles
for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  const { page, errors } = await open(base, "this-week", viewport);
  for (const name of ["this-week", "dropoff", "plan", "limits", "ops", "fish", "fplan", "freports"]) {
    await show(page, name);
    await openAll(page);
    const visible = await page.evaluate(() => document.body.innerText + [...document.querySelectorAll("[data-tip], [title], [aria-label]")]
      .map(e => " " + (e.dataset.tip ?? "") + " " + (e.getAttribute("title") ?? "") + " " + (e.getAttribute("aria-label") ?? "")).join(""));
    const bad = visible.match(/\w\((e?s)\)|\b1 (stops|areas|times|days|passes|reports)\b/g);
    check(!bad, `#523 ${name} ${viewport.width}px: ${bad}`);
  }
  await show(page, "freports");
  check(await page.locator(".rep-print").count() === 0, "#520: no Print log without reports");
  await show(page, "this-week");
  await openAll(page);
  const toggles = await page.locator(".chart-card .seg:visible").count();
  if (toggles) {
    check(await page.getByRole("group", { name: /view as$/ }).count() === toggles, "#521: every chart toggle group has a name");
    check(await page.locator(".chart-card .seg").first().getByRole("button", { name: "Chart", exact: true }).count() === 1, "#521: Chart button named");
  }
  check(await page.locator(".outcome[aria-label]").count() === await page.locator(".outcome").count(), "#521: aria-label set as an attribute by h()");
  await page.evaluate(() => { const d = document.querySelector("#legend details"); if (d) d.open = false; });
  check(!/μ|log₂/.test(await page.locator("#legend").innerText()), "#522: legend formula behind Details");
  check(errors.length === 0, `errors at ${viewport.width}px: ${errors}`);
  await page.close();
}

await browser.close();
for (const f of failures) console.log("FAIL", f);
console.log(failures.length ? `failures: ${failures.length}` : "shell checks passed");
process.exit(failures.length ? 1 : 0);
