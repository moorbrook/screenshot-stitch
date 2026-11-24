// Grades one case folder from capture.ts without a browser: stitches the
// shuffled shots and judges the result with grade.py.
// Usage: bun scripts/grade.ts <case dir> [stitch|refuse] [stitch binary]
// A folder holding two pages' captures (two *manifest.json) is a must-refuse
// case: its shots are mixed. Prints grade.py's JSON line; KEEP=1 leaves
// stitched.png in the folder.
import { readdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

const [dirArg, expectArg, bin] = process.argv.slice(2);
if (dirArg === undefined) throw new Error("usage: bun scripts/grade.ts <case dir> [stitch|refuse] [stitch binary]");
const dir = resolve(dirArg);
const files = readdirSync(dir);
const manifests = files.filter((f) => f.endsWith("manifest.json"));
const expect = expectArg ?? (manifests.length > 1 ? "refuse" : "stitch");
if (expect !== "stitch" && expect !== "refuse") throw new Error(`expect must be stitch or refuse, got ${expect}`);
const shots = files.filter((f) => /shot-\d+\.png$/.test(f)).sort();
// A fixed shuffle per folder: order must come from the pixels.
let h = 2166136261;
for (const c of dir) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
const keyed = shots.map((f, i) => ({ f, k: Math.imul(h ^ (i * 2654435761), 2246822519) >>> 0 }));
keyed.sort((a, b) => a.k - b.k);
const stitch = bin ?? join(import.meta.dir, "..", "target/release/stitch");
const out = join(dir, "stitched.png");
rmSync(out, { force: true });
const run = Bun.spawnSync([stitch, "-o", out, ...keyed.map((x) => join(dir, x.f))], { stderr: "pipe" });
const args = [join(import.meta.dir, "grade.py"), dir, expect, String(run.exitCode)];
if (run.exitCode === 0) args.push(out);
const g = Bun.spawnSync(["uv", "run", "--quiet", ...args], { stderr: "pipe" });
if (g.exitCode !== 0) throw new Error(g.stderr.toString());
const line = g.stdout.toString().trim();
if (run.exitCode !== 0) {
  const parsed: unknown = JSON.parse(line);
  const why = run.stderr.toString().trim().split("\n").at(-1);
  console.log(JSON.stringify(typeof parsed === "object" && parsed !== null ? { ...parsed, stderr: why } : parsed));
} else console.log(line);
if (process.env.KEEP === undefined) rmSync(out, { force: true });
