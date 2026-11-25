// Captures one page the way a person would and writes a case folder that
// grade.ts can judge without a browser.
// Usage: bun scripts/capture.ts <page.html|url> <seed> <out dir> [prefix] [step seed]
// The page gets ?seed=<seed>. The seed also draws the window: size, 1x or 2x
// pixels, scrollbars shown or not. The step seed (default: the seed) draws
// the rest: uneven scroll steps (mostly 40-80% of the window less its header
// and footer bars, sometimes a nudge, a step back up or a jump of up to 95%),
// a hover position and a region crop per shot (edges up to 60 px in at the
// sides, 20 px at top and bottom).
// Writes <prefix>shot-NN.png, <prefix>truth.png (the page with every
// [data-fixed] element hidden) and <prefix>manifest.json: each shot's page
// position, crop and the window rectangles of its fixed elements.
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { renderedItems } from "./dom-lines.ts";
import { launch } from "./cdp.ts";

const [target, seedArg, outArg, prefix = "", stepSeedArg] = process.argv.slice(2);
if (target === undefined || seedArg === undefined || outArg === undefined)
  throw new Error("usage: bun scripts/capture.ts <page.html|url> <seed> <out dir> [prefix] [step seed]");
const seed = Number(seedArg);
// Seeds feed 32-bit generators, so they are limited to that range.
const MAX_SEED = 2 ** 32 - 1;
if (!Number.isSafeInteger(seed) || seed < 1 || seed > MAX_SEED) throw new Error(`seed must be 1..${MAX_SEED}, got ${seedArg}`);
// The window comes from the seed; the steps, hovers and crops from the step
// seed (default: the seed), so two pages of a must-refuse case can share a
// window yet be shot at different places.
const stepSeed = stepSeedArg === undefined ? seed : Number(stepSeedArg);
if (!Number.isSafeInteger(stepSeed) || stepSeed < 1 || stepSeed > MAX_SEED)
  throw new Error(`step seed must be 1..${MAX_SEED}, got ${stepSeedArg}`);
const out = resolve(outArg);
mkdirSync(out, { recursive: true });

// mulberry32, so a capture repeats from its seeds.
function generator(seedValue: number): () => number {
  let state = seedValue >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}
let rand = generator(seed);
const between = (lo: number, hi: number) => lo + Math.floor(rand() * (hi - lo + 1));

const width = between(1000, 1600);
const height = between(600, 1000);
const scale = rand() < 0.5 ? 1 : 2;
const scrollbars = rand() < 0.5;
if (stepSeed !== seed) rand = generator(stepSeed + 0x9e3779b9);
const parsedUrl = /^https?:/.test(target) ? new URL(target) : pathToFileURL(resolve(target));
parsedUrl.searchParams.set("seed", String(seed));
const url = parsedUrl.href;

type Rect = { kind: string; x: number; y: number; w: number; h: number };
type Shot = { file: string; y: number; top: number; bottom: number; left: number; right: number; fixed: Rect[] };

const b = await launch(scrollbars);
await b.call("Page.enable");
await b.call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: false });
await b.call("Page.navigate", { url });
await b.evaluate("new Promise(r => document.readyState === 'complete' ? r() : addEventListener('load', r))");
await b.settle();
// The page area, and the whole window: a visible scrollbar lies between them.
const viewW = await b.number("document.documentElement.clientWidth");
const viewH = await b.number("document.documentElement.clientHeight");
const winW = await b.number("innerWidth");
const fixedNow = async (): Promise<Rect[]> => {
  const v: unknown = await b.evaluate(`[...document.querySelectorAll('[data-fixed]')].flatMap(e => {
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    if (s.display === 'none' || s.visibility === 'hidden' || r.width === 0 || r.height === 0) return [];
    if (r.bottom <= 0 || r.top >= innerHeight) return [];
    return [{ kind: e.dataset.fixed, x: r.left, y: r.top, w: r.width, h: r.height }];
  })`);
  const rects: Rect[] = [];
  if (Array.isArray(v))
    for (const r of v)
      if (typeof r === "object" && r !== null && "kind" in r && "x" in r && "y" in r && "w" in r && "h" in r)
        rects.push({ kind: String(r.kind), x: Number(r.x), y: Number(r.y), w: Number(r.w), h: Number(r.h) });
  // A visible scrollbar is a fixed column whose thumb moves.
  if (winW > viewW) rects.push({ kind: "side", x: viewW, y: 0, w: winW - viewW, h: viewH });
  return rects;
};

const readItems = async (fixed: boolean) => {
  const value = await b.evaluate(`(${renderedItems})(${fixed})`);
  if (!value || typeof value !== "object" || !("lines" in value) || !Array.isArray(value.lines)
      || !("blocks" in value) || !Array.isArray(value.blocks)) throw new Error("DOM line collection failed");
  return value as ReturnType<typeof renderedItems>;
};
const fixedItems: ReturnType<typeof renderedItems>[] = [];
const shots: Shot[] = [];
let y = 0;
for (let guard = 0; guard < 200; guard++) {
  const total = await b.number("document.scrollingElement.scrollHeight");
  await b.evaluate(`scrollTo({ top: ${y}, behavior: 'instant' })`);
  await b.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: between(0, viewW - 1), y: between(0, viewH - 1) });
  await b.settle();
  const at = await b.number("scrollY");
  const left = between(0, 60);
  const right = winW - between(0, 60);
  const top = between(0, 20);
  const bottom = viewH - between(0, 20);
  const file = `${prefix}shot-${String(shots.length).padStart(2, "0")}.png`;
  await b.capture({ clip: { x: left, y: at + top, width: right - left, height: bottom - top, scale: 1 } }, join(out, file));
  shots.push({ file, y: at, top, bottom, left, right, fixed: await fixedNow() });
  fixedItems.push(await readItems(true));
  if (at + viewH >= total) break;
  // A person scrolls by what moves: the window less the header and footer
  // bars on screen now.
  const bars = shots[shots.length - 1]?.fixed
    .filter((r) => r.kind === "header" || r.kind === "footer")
    .reduce((sum, r) => sum + Math.max(0, Math.min(r.y + r.h, viewH) - Math.max(r.y, 0)), 0) ?? 0;
  // Forward steps stay under the moving height, so shots keep shared rows.
  const moving = Math.max(viewH - bars, 2);
  const forward = (lo: number, hi: number) => Math.max(1, Math.min(between(lo, hi), moving - 1));
  const roll = rand();
  const step =
    roll < 0.1 ? forward(40, 120)
    : roll < 0.15 ? -between(100, 300)
    : roll < 0.2 ? forward(Math.floor(moving * 0.8), Math.floor(moving * 0.95))
    : forward(Math.floor(moving * 0.4), Math.floor(moving * 0.8));
  y = Math.max(0, Math.min(at + step, total - viewH));
}
// Truth: the page with its fixed elements hidden (layout unchanged). A capture
// beyond the viewport needs no scrollbar, so the page would lay out wider by
// the scrollbar and move centred content; where the shots show one, a stable
// gutter keeps their width.
await b.evaluate(`(() => { const s = document.createElement('style');
  s.textContent = '[data-fixed]{visibility:hidden !important}' +
    (${winW > viewW} ? 'html{scrollbar-gutter:stable !important}' : '');
  document.head.append(s); })()`);
await b.evaluate("scrollTo({ top: 0, behavior: 'instant' })");
await b.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: 0, y: 0 });
await b.settle();
const total = await b.number("document.scrollingElement.scrollHeight");
await b.capture({ captureBeyondViewport: true, clip: { x: 0, y: 0, width: viewW, height: total, scale: 1 } }, join(out, `${prefix}truth.png`));
const body = await readItems(false);
const first = shots.reduce((a, b) => b.y + b.top < a.y + a.top ? b : a);
const last = shots.reduce((a, b) => b.y + b.bottom > a.y + a.bottom ? b : a);
const firstRow = first.y + first.top, lastRow = last.y + last.bottom;
const bars = [{ shot: first, kind: "header" }, { shot: last, kind: "footer" }];
const x0 = Math.min(...shots.map(t => t.left)), x1 = Math.max(...shots.map(t => t.right));
type Item = ReturnType<typeof renderedItems>["lines"][number] | ReturnType<typeof renderedItems>["blocks"][number];
function locate<T extends Item>(item: T, source?: Shot) {
  const { box, ...fields } = item;
  const pageBox = [Math.floor(box.left * scale), Math.floor(box.top * scale),
    Math.ceil(box.right * scale), Math.ceil(box.bottom * scale)];
  const shot = item.fixed === "header" ? first : item.fixed === "footer" ? last : undefined;
  const rect = [Math.max(pageBox[0], (shot?.left ?? x0) * scale),
    Math.max(pageBox[1], (shot ? shot.y + shot.top : firstRow) * scale),
    Math.min(pageBox[2], (shot?.right ?? x1) * scale),
    Math.min(pageBox[3], (shot ? shot.y + shot.bottom : lastRow) * scale)];
  const covered = !item.fixed && bars.some(({ shot: t, kind }) =>
    t.fixed.some(r => r.kind === kind && r.x * scale <= rect[0] &&
      (t.y + r.y) * scale <= rect[1] && (r.x + r.w) * scale >= rect[2] &&
      (t.y + r.y + r.h) * scale >= rect[3]));
  const expectedBox = !covered && (!item.fixed || (shot && shot === source)) && rect[2] > rect[0] && rect[3] > rect[1]
    ? rect.map((v, i) => v - (i % 2 ? firstRow : x0) * scale) : null;
  return { ...fields, pageBox, expectedBox, ...(source && { shot: source.file }) };
}
function ordered(key: "lines" | "blocks") {
  const items = body[key].map(item => locate(item));
  for (const [i, snapshot] of fixedItems.entries()) {
    const source = shots[i];
    for (const item of snapshot[key]) items.push(locate(item, source));
  }
  return items.sort((a, b) => a.pageBox[1] - b.pageBox[1] || a.pageBox[0] - b.pageBox[0]);
}
const lines = ordered("lines"), blocks = ordered("blocks");
writeFileSync(
  join(out, `${prefix}manifest.json`),
  JSON.stringify({ page: target, url, seed, window: [width, height], scale, scrollbars, viewW, viewH, winW, total, shots, lines, blocks }, null, 1),
);
b.close();
process.exit(0);
