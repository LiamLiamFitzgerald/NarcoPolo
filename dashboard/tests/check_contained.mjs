// Containment checks (#509, #510, #511, #540, #541, #542). Needs Node and Playwright with Chromium.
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

// #541: no two place labels overlap. Rects are read in the page.
function labelOverlaps() {
  const r = [...document.querySelectorAll(".m3-pin")].filter(e => e.style.display !== "none" && !e.hidden).map(e => [e, e.getBoundingClientRect()]);
  const out = [];
  r.forEach(([a, A], i) => r.slice(i + 1).forEach(([b, B]) => {
    if (A.left < B.right - 1 && B.left < A.right - 1 && A.top < B.bottom - 1 && B.top < A.bottom - 1) out.push(`labels #${a.firstChild.textContent} and #${b.firstChild.textContent} overlap`);
  }));
  return out;
}

// #540: on a phone the controls sit behind one menu button, and the starting view shows every Irish place;
// #541: labels never overlap, at the start and close up on the top place.
async function scene3dProblems(page, width) {
  const out = [];
  const start = await page.evaluate(() => {
    const box = document.getElementById("scene3dBox"), R = box.getBoundingClientRect(), vis = e => !!e && getComputedStyle(e).display !== "none" && e.getClientRects().length > 0;
    const pins = [...box.querySelectorAll(".m3-pin:not([data-area])")].filter(e => !e.hidden);
    const off = pins.filter(e => { const r = e.getBoundingClientRect(); return e.style.display === "none" || r.left < R.left || r.right > R.right || r.top < R.top || r.bottom > R.bottom; });
    return { menu: vis(box.querySelector(".m3-menu")), groups: vis(box.querySelector(".m3-go")) && vis(box.querySelector(".m3-tog")), pins: pins.length, off: off.map(e => `#${e.firstChild.textContent}`) };
  });
  if (!start.pins) out.push("no place labels");
  if (start.off.length) out.push(`starting view leaves places off screen: ${start.off.join(", ")}`);
  if (width < 760) {
    if (!start.menu || start.groups) out.push("controls are not folded behind one menu button");
    else {
      await page.click(".m3-menu", { timeout: 5000 });
      if (!(await page.evaluate(() => getComputedStyle(document.querySelector(".m3-go")).display !== "none"))) out.push("menu button does not show the controls");
      await page.click(".m3-menu");
    }
  } else if (start.menu || !start.groups) out.push("controls are hidden behind a menu on a wide screen");
  out.push(...(await page.evaluate(labelOverlaps)));
  if (width < 760) await page.click(".m3-menu");
  await page.click("[data-go=top]", { timeout: 5000 });
  await page.waitForTimeout(1800);
  out.push(...(await page.evaluate(labelOverlaps)).map(f => `top place: ${f}`));
  return out;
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
  if (s3.canvas) {
    const found = await scene3dProblems(page, width).catch(e => [`check stopped: ${String(e).split("\n")[0]}`]);
    for (const f of found) failures.push(`${width}px #scene3d: ${f}`);
  }
  for (const e of errors) failures.push(`${width}px page error: ${e}`);
  await page.close();
}
await browser.close();
for (const f of failures) console.error("FAIL", f);
console.log(failures.length ? `${failures.length} failure(s)` : "contained: all checks passed");
process.exit(failures.length ? 1 : 0);
