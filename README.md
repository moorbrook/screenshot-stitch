# screenshot-stitch

Joins overlapping screenshots of one scrolling view into a single long image, finding the order and overlap from the pixels.

```sh
cargo build --release --locked
target/release/stitch -o out.png shot1.png shot2.png
```

Supply 8-bit RGB or RGBA PNGs in any order. Keep the same zoom and include several rows of shared text in each adjacent pair. The output retains the first input file’s PNG colour profile and physical pixel dimensions when present.

Use `--timings` to print decode, match, compose and encode times. The encoder uses the `png` crate’s Fast setting (fdeflate). The reference pair produces a 1988 × 2500 RGBA PNG of 1,900,226 bytes.

## Speed

Reference pair on an MBP-M5Pro (Apple M5 Pro, 15 cores), release build, warm, 10 alternated rounds of one run per side:

| | median wall time |
|---|---|
| `stitch` | 39.5 ms (decode 10.4, match 14.5, compose 0.7, encode 10.4 ms) |
| uv/NumPy prototype | 7.58 s (7.4 s when first measured) |

That is about 190 times faster. Reproduce with `cargo build --release --locked && bun scripts/bench.ts 10 <prototype.py>`. The prototype argument is optional; leave it out to time `stitch` alone. Every change must keep or improve these numbers.
