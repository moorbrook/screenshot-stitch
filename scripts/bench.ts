// Times the release stitcher on the reference pair, alternating one run of
// each side per round so drift hits both equally.
// Usage: bun scripts/bench.ts [rounds] [prototype.py]
// With a prototype path, each round also runs `uv run <prototype> top bottom out`.
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dir, "..");
const rounds = Number(process.argv[2] ?? "10");
if (!Number.isSafeInteger(rounds) || rounds < 1) throw new Error(`rounds must be a positive integer, got ${process.argv[2]}`);
const prototype = process.argv[3];
const top = join(root, "tests/fixtures/reference/top.png");
const bottom = join(root, "tests/fixtures/reference/bottom.png");
const scratch = mkdtempSync(join(tmpdir(), "stitch-bench-"));
process.on("exit", () => rmSync(scratch, { recursive: true, force: true }));
const out = join(scratch, "out.png");
const stitch = join(root, "target/release/stitch");

type Phases = Record<string, number>;

function timed(argv: string[]): { ms: number; stderr: string } {
  const start = performance.now();
  const run = Bun.spawnSync(argv, { stdout: "ignore", stderr: "pipe" });
  const ms = performance.now() - start;
  if (run.exitCode !== 0) throw new Error(`${argv.join(" ")} failed: ${run.stderr.toString()}`);
  return { ms, stderr: run.stderr.toString() };
}

function phases(stderr: string): Phases {
  const result: Phases = {};
  for (const [, name, value, unit] of stderr.matchAll(/(\w+)=([\d.]+)(ms|µs|s)/g)) {
    if (name === undefined || value === undefined) continue;
    const scale = unit === "s" ? 1000 : unit === "µs" ? 0.001 : 1;
    result[name] = Number(value) * scale;
  }
  return result;
}

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? (s[mid] ?? 0) : ((s[mid - 1] ?? 0) + (s[mid] ?? 0)) / 2;
};

const sides: Record<string, () => { ms: number; stderr: string }> = {
  // stitch keeps an existing output, so each run gets a fresh name; the
  // removal stays outside the timing.
  stitch: () => {
    rmSync(out, { force: true });
    return timed([stitch, "--timings", "-o", out, top, bottom]);
  },
};
if (prototype !== undefined) sides.prototype = () => timed(["uv", "run", prototype, top, bottom, join(scratch, "prototype.png")]);

for (const run of Object.values(sides)) run(); // warm caches, uv env and page cache
const wall: Record<string, number[]> = {};
const split: Record<string, number[]> = {};
const names = Object.keys(sides);
for (let round = 0; round < rounds; round++) {
  const order = round % 2 === 0 ? names : [...names].reverse();
  for (const name of order) {
    const side = sides[name];
    if (side === undefined) continue;
    const { ms, stderr } = side();
    (wall[name] ??= []).push(ms);
    if (name === "stitch") {
      for (const [phase, value] of Object.entries(phases(stderr))) (split[phase] ??= []).push(value);
    }
  }
}
for (const [name, xs] of Object.entries(wall)) {
  console.log(`${name}: median wall ${median(xs).toFixed(1)} ms over ${xs.length} runs (min ${Math.min(...xs).toFixed(1)}, max ${Math.max(...xs).toFixed(1)})`);
}
console.log(
  "stitch phases (median ms): " +
    Object.entries(split)
      .map(([phase, xs]) => `${phase}=${median(xs).toFixed(1)}`)
      .join(" "),
);
