# screenshot-stitch

Joins overlapping screenshots of one scrolling view (terminal output, agent transcripts, long pages) into one tall image. Speed is the point of the project: every change keeps or improves the measured time in the README.

## Behaviour

- Order comes from image content, never from file names or timestamps. Ties use deterministic `content_rank` (`src/v2/graph.rs`).
- A join of A then B places B's body at `(dy, dx)` relative to A after subtracting harmonized per-frame fixed chrome insets (`ChromeInsets`), and composition executes a flat 3-phase `ComposePlan` (`src/v2/compose_plan.rs`):
  1. Phase 1 (`phase1_blits`): non-overlapping base body strips in content order (full width of each frame's body rows; earlier frames fill gaps left between trimmed frames).
  2. Phase 2 (repairs): clean-donor patches overwriting localized transient/floating perturbations or sticky edge chrome bands inside overlaps, plus first-shot fallback for edge bands where needed.
  3. Phase 3 (canonical fixed chrome): the first frame's fixed header strip and the final frame's fixed footer strip drawn once on top.
- Widths and horizontal offsets may differ. The output canvas is the union box of all placed images; uncovered pixels take the background colour of the first image (`background_for_body` / `background_for_src`).
- Untrusted sizes are checked before allocating: an image over `png_io::MAX_PIXELS` (`2^28`) is refused from its header, buffers are reserved fallibly, and `check_canvas_budget` enforces canvas area `<= 4 * placed` and `<= MAX_PIXELS`, checked in planning and again before rendering. Files are opened non-blocking and must be regular files.

## V2 architecture & matching rules

- **Signatures & CompactPlane (`src/v2/sig.rs`):** Each `ShotV2` extracts horizontal SIMD deadzone 2-bit edge codes and 2D winnowed `Anchor64` strips (`STRIP_W_64 = 64`, `WIN_X_64 = 64`, `WIN_Y_64 = 3`; or `STRIP_W_16 = 16`, `WIN_X_16 = 8`, `WIN_Y_16 = 2` scale), edge colour steps (`top_steps` / `bot_steps`) for solid fixed bars, and per-cell frequency histograms (`cell_freq`). `CompactPlane` stores 8-bit luma `y`, packed 4+4-bit `cbcr`, and 2-bit edge codes (plus `raw_pixels` for frames with `width * height <= 65_536`).
- **Direct 2D Hough voting & fallback (`src/v2/hough.rs`):** `propose_pair_src` votes anchors directly into `(dy, dx)` buckets split into `window_peaks` (`|dy| <= 64` or screen-edge bar shifts) and `body_peaks`. For narrow or short frames (`min_w < 96 || min_h < 16`, and `< 190px` when anchor peaks are empty), `propose_narrow_fallback` runs an `O(W * H)` exact/quantized row-prefix-hash search over shared halves. Folder scans use `propose_folder_pairs` with a global inverted index (`MAX_FOLDER_BUCKET = 128`).
- **Connectedness verifier & MDL ranking (`src/v2/verify.rs`):** Candidates run a coarse check followed by an exact/compact cell grid (`8x16`, or `1x1` crisp grid for narrow frames `< 32px` wide). Diff cells are segmented into 8-connected components; optional left/right scrollbar edge strips, a sticky/fade edge band, and up to two compact transient or floating boxes (distinguishing single-component hollow borders from multi-island card shifts) are excised while the clean core must match strictly, scored by inverse-frequency MDL.
- **Unified chrome discovery (`src/v2/chrome.rs`):** `solve_pair_src` / `solve_pair_with_peaks_src` pair `body_peaks` with `WinBarCache` windows (`top_aligned`/`top_shifted` and `bot_aligned`/`bot_shifted`, max bar height `h / 3`, bridging small animated sub-holes via `find_bar_extent`), detect fixed sidebars, guard against bar-on-bar chrome overlaps (`classify_pure_chrome_overlap`), and retry one-sided trims (`BarMode::KeepUpperFooter`, `BarMode::KeepLowerHeader`) when repeated edge passages overlap.
- **Chain search (`src/v2/graph.rs`):** `plan_v2` / `plan_v2_src` find the highest-scoring complete directed chain (dropping dead prefixes and stopping at `SEARCH_LIMIT = 2^20`), harmonize insets (`assemble_v2_plan`), select third-party or neighbor clean repair donors, and emit `ComposePlan`.

## Model-checked code

- `build_compose_phases` (`src/v2/compose_plan.rs`), which converts the chain's sizes, order, harmonized `ChromeInsets`, and `ChainLink` offsets/repairs into the canvas dimensions and 3-phase `BlitRect` lists, is checked with Kani for 1, 2, and 3 frames (with and without repairs) over unconstrained symbolic sizes, insets, offsets, and repair boxes (`verify_n<const N: usize, const WITH_REPAIRS: bool>`): it refuses cleanly, or every `BlitRect` source and destination rectangle lies strictly within its frame and canvas and Phase-1 strips tile the non-chrome canvas height cleanly.
- Run:
  ```sh
  cargo kani --harness v2::compose_plan::proofs::compose_plan_1
  cargo kani --harness v2::compose_plan::proofs::compose_plan_2
  cargo kani --harness v2::compose_plan::proofs::compose_plan_3
  ```
- Kani 0.68 cannot compile code that builds an `anyhow` error, so model-checked functions in `compose_plan.rs` return `Result<_, &'static str>` and callers in `graph.rs` / `lib.rs` convert.

## Scan rules (`src/v2/graph.rs`, `src/scan.rs`)

- Exact duplicates (identical `content_hash` + pixels) and near duplicates (`is_near_duplicate_src`, same dimensions with high clean cell agreement) cluster into connected components collapsed onto a member matching every other member in `content_rank` order; clusters without such a centre become ambiguous and leave the graph.
- Joins use `DEFAULT_SCAN_FLOOR = 12` (named-file `plan` / `--parts` named inputs use `3`). Pairwise candidates come from `propose_folder_pairs` (plus narrow/fallback checks) and `solve_pair_with_peaks_src`, including one-sided bar retries for repeated edge passages (kata `74p2`) while rejecting bar-on-bar overlaps (`PureChromeKind::BothBars`). Weaker pairs (`>= 3` and `< 12` rows) are reported in `weak` and not joined.
- Containment (`check_containment_src`, `CONTAIN_FLOOR = 12`, >= 95% matched inside outer columns; ties broken by `content_rank` never filename) removes contained shots unless they link to shots outside the container's reach (reported as ambiguous).
- Connected components build a maximum spanning tree (by MDL/match score with `content_rank` ties). Adjacent shots in scroll order whose vertical rows overlap must pass body verification, and non-tree cycle edges that disagree with layout and score at least as high as the weakest path edge mark the group ambiguous. `--parts` searches for disjoint valid chains within `SEARCH_LIMIT` and verifies each selected part through full planning (`JOIN_FLOOR = 12` for scans, `3` for `parts` from CLI inputs).

## Reference pair

`tests/fixtures/reference/{top,bottom}.png` (1975x1872 and 1987x1557, RGBA, sRGB, 72 dpi). Correct join: bottom at dy=943, dx=-13 (bottom column c lies on top column c-13). 876 of the 929 overlap rows are identical in RGB; the rest are a "↓ 25 lines" badge in the last 52 rows of the top image and one hover underline at overlap row 692. Output is 1988x2500.

## Build and test

```sh
cargo nextest run --locked --no-run
cargo nextest run --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

### Fuzzing

`fuzz/` holds three cargo-fuzz targets. `crop_rebuild` and `scan_names` share a generator (`fuzz/fuzz_targets/gen.rs`, a random text page cut into 2-5 shuffled overlapping shots); `raw_plan` builds its own palette frames.

- `crop_rebuild`: the shots must reconstruct the generated page pixel for pixel. A refusal is allowed when an overlap or the canvas falls outside the documented limits. When all shots agree on the first or last body row at the same screen position, an aligned bar can change the result. When a detected shifted header or footer takes body rows, the expected image uses the remaining bodies to place each seam and choose the margin colour. A refusal is allowed if the remaining bodies lose an extension or fall below the overlap thresholds. Changing input order must give the same result, and adding an exact duplicate must preserve scan groups.
- `raw_plan`: random small frames never panic, every frame is placed once inside the canvas, and reversing the input gives the same image.
- `scan_names`: in one case of two, the last two shots show their overlap again at one edge, at the same screen rows and columns, so that a pairwise comparison takes it for a fixed bar (the kata 74p2 shape), and in one case of two of the rest a near copy of one shot is added (one pixel changed). No shot is both grouped, unjoinable or a duplicate copy at once, and a contained shot is neither grouped nor a copy; ambiguities may name any shot. When every overlap meets scan's join floor and no near duplicate was dropped, every shot is in some list. Renaming changes nothing but the names, identical copies counting as one (kata zeye).

Run each for about 10 minutes before landing a change to `v2::{sig, hough, verify, chrome, graph, compose_plan}`:

```sh
cd fuzz && cargo +nightly fuzz run -s none <target> -- -max_total_time=600
```

On macOS, `-s none` is required: AddressSanitizer deadlocks at start-up (it spins in `AsanInitFromRtl`), so a sanitized target never reaches its first input. On node01, the default sanitizer works. `cargo afl build --release --no-default-features --features afl` builds the same targets for AFL++.

### Browser captures

`scripts/capture.ts` and `scripts/grade.ts` capture synthetic pages in headless Chrome and grade the pixels against the page with its `[data-fixed]` elements hidden and its header and footer drawn once. The manifest records DOM line boxes in page and expected-image pixels. The image line grade checks bands at their expected positions and searches changed regions for moved or doubled lines. A correct seam through a line passes. A damaged line is mixed when several shots together supply the band and no single shot does.

Pass `--text <file>` to align a merged text sequence with the fully visible DOM lines in reading order. The text grade shares the image line mask and reports partly visible lines separately. It derives rows and columns from the manifest boxes. Run `uv run scripts/test_line_grade.py` to check both grades. Stitch failure classes also get a Rust test or a fuzz mode. Pages under `tests/web/` take `?seed=` and declare every element fixed to the window.

## Landing

Commit on `work/<issue>` in your own worktree, then `swarm pr <issue>` and `swarm land <issue>`. Kata project `screenshot-stitch`. No GitHub CI. Scripts are bun TypeScript; Python only through `uv run`.
