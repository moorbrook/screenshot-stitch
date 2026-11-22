# screenshot-stitch

Joins overlapping screenshots of one scrolling view into a single long image, finding the order and overlap from the pixels.

```sh
cargo build --release --locked
target/release/stitch -o out.png shot1.png shot2.png
```

Supply 8-bit RGB or RGBA PNGs in any order. Keep the same zoom and include several rows of shared text in each adjacent pair. The output retains the first input file’s PNG colour profile and physical pixel dimensions when present.

Use `--timings` to print decode, match, compose and encode times. The encoder uses the `png` crate’s Fast setting (fdeflate). The reference pair produces a 1988 × 2500 RGBA PNG of 1,900,226 bytes.

## Scanning a folder

```sh
target/release/stitch scan a sample screenshots folder          # report only
target/release/stitch scan a sample screenshots folder --json   # the same report as JSON
target/release/stitch scan a sample screenshots folder --stitch ~/stitched
```

`scan` reads every PNG directly in the folder and reports which shots form one scroll. For each group it lists the shots in order, and each join's dy, dx and matching rows. It also lists:

- exact and near duplicates, which are collapsed onto the first name;
- shots contained in another, such as a stitched output beside its inputs;
- ambiguous shots, such as one with two different continuations;
- weak matches and possible containments, which are listed but not acted on;
- skipped files, as a count of non-PNG files and a list of unreadable PNGs.

Membership comes from content only; file names only order the output.

Scanning `a sample screenshots folder` on the Apple M5 Pro takes 0.91 s ± 0.04 s (hyperfine, 10 warm runs, release build). That folder holds 98 PNGs (175 MP, all 4,753 pairs compared) and 144 other files. Loading takes about 120 ms and matching about 750 ms.

By default `scan` writes nothing. `--stitch <dir>` writes one `<first shot>-stitched.png` per group into that folder. It refuses the scanned folder unless `--into-scanned-dir` is given, and it never overwrites a file. The scan decodes each file once and keeps only its row signatures. `--stitch` decodes a group's files a second time, because the scan kept no pixels.

## Speed

Reference pair on an Apple M5 Pro (15 cores), release build, warm, 10 alternated rounds of one run per side:

| | median wall time |
|---|---|
| `stitch` | 39.5 ms (decode 10.4, match 14.5, compose 0.7, encode 10.4 ms) |
| uv/NumPy prototype | 7.58 s (7.4 s when first measured) |

That is about 190 times faster. Reproduce with `cargo build --release --locked && bun scripts/bench.ts 10 <prototype.py>`. The prototype argument is optional; leave it out to time `stitch` alone. Every change must keep or improve these numbers.
