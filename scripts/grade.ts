// Grades one case folder from capture.ts without a browser: stitches the
// shuffled shots its manifests list and judges the result with grade.py.
// Usage: bun scripts/grade.ts <case dir> [stitch|refuse] [stitch binary] [--text file]
// A folder holding two pages' captures (two *manifest.json) is a must-refuse
// case: its shots are mixed. Prints grade.py's JSON line. With KEEP=<file>,
// the stitched image is copied there (never over an existing file).
import { constants, copyFileSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const argv = process.argv.slice(2);
const flag = argv.indexOf("--text");
const textFile = flag < 0 ? undefined : argv.splice(flag, 2)[1];
if (flag >= 0 && !textFile) throw new Error("--text needs a file");
const [dirArg, expectArg, bin] = argv;
if (dirArg === undefined) throw new Error("usage: bun scripts/grade.ts <case dir> [stitch|refuse] [stitch binary] [--text file]");
const dir = resolve(dirArg);
const manifests = readdirSync(dir).filter((f) => f.endsWith("manifest.json")).sort();
if (manifests.length === 0) throw new Error(`${dir} has no manifest`);
const expect = expectArg ?? (manifests.length > 1 ? "refuse" : "stitch");
if (expect !== "stitch" && expect !== "refuse") throw new Error(`expect must be stitch or refuse, got ${expect}`);
// The shots the manifests list, so stale files from another capture are ignored.
const shots: string[] = [];
for (const m of manifests) {
  const parsed: unknown = JSON.parse(readFileSync(join(dir, m), "utf8"));
  if (typeof parsed !== "object" || parsed === null || !("shots" in parsed) || !Array.isArray(parsed.shots))
    throw new Error(`${m} lists no shots`);
  for (const s of parsed.shots) {
    if (typeof s !== "object" || s === null || !("file" in s) || typeof s.file !== "string") throw new Error(`${m}: bad shot`);
    if (!existsSync(join(dir, s.file))) throw new Error(`${m}: ${s.file} is missing`);
    shots.push(s.file);
  }
}
// A fixed shuffle per folder: order must come from the pixels.
let h = 2166136261;
for (const c of dir) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
const keyed = shots.map((f, i) => ({ f, k: Math.imul(h ^ (i * 2654435761), 2246822519) >>> 0 }));
keyed.sort((a, b) => a.k - b.k);
const stitch = bin ?? join(import.meta.dir, "..", "target/release/stitch");
const scratch = mkdtempSync(join(tmpdir(), "stitch-grade-"));
process.on("exit", () => rmSync(scratch, { recursive: true, force: true }));
const out = join(scratch, "stitched.png");
// Inputs go through links with fixed names, so stitch's messages name no
// path the case folder chose.
const inputs = keyed.map((x, i) => {
  const link = join(scratch, `in-${String(i).padStart(3, "0")}.png`);
  symlinkSync(join(dir, x.f), link);
  return link;
});
const run = Bun.spawnSync([stitch, "-o", out, ...inputs], { stderr: "pipe" });
const stderr = run.stderr.toString().trim();
// Only stitch's refusal to join is a decision; anything else is a failure.
// The refusal's own line names two of the links by their exact paths; a
// decode or other error does not take that shape, whatever the paths hold.
const linkPattern = `${scratch.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}/in-\\d{3}\\.png`;
const refusal = new RegExp(`^Error: cannot join ${linkPattern} and ${linkPattern}$`, "m");
const outcome = run.exitCode === 0 ? "stitched" : refusal.test(stderr) ? "refused" : "error";
const args = [join(import.meta.dir, "grade.py"), dir, expect, outcome];
if (outcome === "stitched") args.push(out);
if (textFile !== undefined) args.push("--text", textFile);
const g = Bun.spawnSync(["uv", "run", "--quiet", ...args], { stderr: "pipe" });
if (g.exitCode !== 0) throw new Error(g.stderr.toString());
const parsed: unknown = JSON.parse(g.stdout.toString());
const line = typeof parsed === "object" && parsed !== null ? parsed : {};
console.log(JSON.stringify(outcome === "stitched" ? line : { ...line, stderr: stderr.split("\n").at(-1)?.trim() }));
const keep = process.env.KEEP;
// Created exclusively: an existing file, even one written meanwhile, stays.
if (keep !== undefined && outcome === "stitched") copyFileSync(out, keep, constants.COPYFILE_EXCL);
