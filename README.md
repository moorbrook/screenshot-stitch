# screenshot-stitch

Joins overlapping screenshots of one scrolling view into a single long image, finding the order and overlap from the pixels.

```sh
cargo build --release --locked
target/release/stitch -o out.png shot1.png shot2.png
```

Supply 8-bit RGB or RGBA PNGs in any order. Keep the same zoom and include several rows of shared text in each adjacent pair. The output retains the first input file’s PNG colour profile and physical pixel dimensions when present.

Use `--timings` to print decode, match, compose and encode times. The encoder uses the `png` crate’s Fast setting (fdeflate). The reference pair produces a 1988 × 2500 RGBA PNG of 1,900,226 bytes.
