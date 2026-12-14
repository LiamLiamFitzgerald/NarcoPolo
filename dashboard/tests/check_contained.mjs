// Containment checks (#509, #510, #511, #542). Needs Node and Playwright with Chromium.
// Usage: node dashboard/tests/check_contained.mjs <base-url>   (the page served by dashboard/app.py)
// With every disclosure open, at 1400 and 390 px: no chart mark is drawn outside its own <svg>, and the 3D
// map starts (a canvas, no warning). Exits 1 on any failure.
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const base = process.argv[2];
if (!base) { console.error("usage: node dashboard/tests/check_contained.mjs <base-url>"); process.exit(2); }
const failures = [];
const CHART_SCREENS = ["dropoff", "this-week", "limits", "fisheries", "plan"];

function marksOutside() {
  const out = [];
  for (const svg of document.querySelectorAll("svg.chart")) {
    const R = svg.getBoundingClientRect();
    if (!R.width || getComputedStyle(svg).overflow !== "visible") continue;
    for (const m of svg.querySelectorAll("line,circle,rect,path,polyline,polygon,text")) {
      if (m.closest("defs,pattern,clipPath,marker")) continue;
      const r = m.getBoundingClientRect();
      if (!r.width && !r.height) continue;
      const d = Math.max(R.top - r.top, r.bottom - R.bottom, R.left - r.left, r.right - R.right);
      if (d > 3) out.push(`${svg.getAttribute("aria-label")}: ${m.tagName} ${Math.round(d)} px outside`);
    }
  }
  return out;
}

// #542: a chart is never drawn larger than its own viewBox, so its labels stay at the page's label size.
// #511: every url(#id) fill a chart mark uses resolves to a pattern inside a rendered <svg>.
function chartProblems() {
  const out = [];
  for (const svg of document.querySelectorAll("svg.chart:not(.swatch)")) {
    const R = svg.getBoundingClientRect(), vw = svg.viewBox.baseVal?.width;
    if (!R.width || !vw) continue;
    if (R.width > vw + 1) out.push(`${svg.getAttribute("aria-label")}: drawn ${Math.round(R.width)} px wide, viewBox ${vw}`);
    for (const m of svg.querySelectorAll("[class]")) {
      const id = /url\("?#([^")]+)/.exec(getComputedStyle(m).fill)?.[1];
      if (!id) continue;
      const host = document.getElementById(id)?.closest("svg");
      if (!host || !host.getClientRects().length) out.push(`${svg.getAttribute("aria-label")}: fill #${id} is not rendered`);
    }
  }
  return [...new Set(out)];
}

const browser = await chromium.launch();
for (const width of [1400, 390]) {
  const page = await browser.newPage({ viewport: { width, height: 900 }, reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  for (const screen of CHART_SCREENS) {
    await page.goto(`${base}/index.html#${screen}`);
    await page.waitForTimeout(1200);
    await page.evaluate(() => document.querySelectorAll("details").forEach(d => { d.open = true; }));
    await page.waitForTimeout(300);
    for (const f of await page.evaluate(marksOutside)) failures.push(`${width}px #${screen}: ${f}`);
    for (const f of await page.evaluate(chartProblems)) failures.push(`${width}px #${screen}: ${f}`);
  }
  await page.goto(`${base}/index.html#scene3d`);
  await page.waitForTimeout(3000);
  const s3 = await page.evaluate(() => {
    const box = document.getElementById("scene3dBox");
    return { canvas: !!box.querySelector("canvas"), warning: box.querySelector(".empty")?.textContent ?? "" };
  });
  if (!s3.canvas || s3.warning) failures.push(`${width}px #scene3d: no 3D canvas (${s3.warning.trim()})`);
  for (const e of errors) failures.push(`${width}px page error: ${e}`);
  await page.close();
}
await browser.close();
for (const f of failures) console.error("FAIL", f);
console.log(failures.length ? `${failures.length} failure(s)` : "contained: all checks passed");
process.exit(failures.length ? 1 : 0);
