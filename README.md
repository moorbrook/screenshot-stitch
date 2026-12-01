# screenshot-stitch

`stitch` joins overlapping screenshots of one scrolling view, such as terminal output, an agent transcript or a long web page, into one tall PNG. It works out the order and the overlap from the pixels, so the shots can be given in any order under any names. `stitch scan` looks through a folder and reports which shots belong together.

## Install

Install from [crates.io](https://crates.io/crates/screenshot-stitch) (edition 2024, current stable Rust toolchain):

```sh
cargo install screenshot-stitch --locked
```

Or build from a local checkout:

```sh
cargo build --release --locked        # binary at target/release/stitch
cargo install --path . --locked       # or install it into ~/.cargo/bin
```

The examples below call `stitch`, which needs `~/.cargo/bin` on your `PATH`. With only the build step, run `target/release/stitch` instead.

## Stitching shots

```sh
stitch -o page.png shot3.png shot1.png shot2.png
```

The output is the whole scroll from top to bottom. To get a good join:

- Take every shot at the same zoom.
- Give 8-bit RGB or RGBA PNGs.
- Make sure each shot shares several lines of text with the next one. As a guide, share twelve or more lines; blank rows don't count. Outside localized hover boxes, floating badges, scrollbars, and sticky edge bands (which `stitch` excises from the check), the remaining shared core must match cleanly, and the shots must share at least half the narrower one's width and at least two columns.

The shots may differ in width, and may be shifted sideways relative to each other, for example by a resized window or a scroll bar. The canvas covers every placed shot, and any part no shot covers is filled with the first shot's background colour.

A header, footer, or sidebar that stays fixed across shots appears once in the output (header from the first shot in scroll order, footer from the last). Examples are a status bar, a tab strip, a prompt line, a navigation rail, or a site's top bar. Shots cut out by hand with a region tool may each show a few more or fewer of the bar's rows, and start a few columns further left or right: `stitch` locates shifted headers and footers as long as the shots' top (or bottom) edges differ by at most 64 rows, and bridges small enclosed animated sub-regions inside them (such as loading placeholders or small status changes). An unenclosed change on the outermost shared edge row (such as a full-edge changing widget) can still stop a bar from being detected there.

Where two shots overlap, later frames supply the base body strips below the fixed header, while localized differences inside the overlap are cleaned up rather than corrupting the page: a "↓ 25 lines" badge, cursor, or transient card near the bottom edge disappears, a changing sticky header near the top of an overlap is kept from the shot above, and localized hover cards or floating overlays in the middle of an overlap are repaired from an unperturbed donor shot when available. Marginal gaps left by narrower or horizontally shifted frames still take the first shot's background colour.

The output keeps the first input's colour profile (an sRGB chunk or an ICC profile) and physical pixel size when it has them.

`stitch` keeps an existing file at the `-o` name and refuses, unless you pass `--force` to replace it. It never overwrites one of its inputs, even with `--force`, whether you name it directly, through a symlink, or by a different spelling of its name (on macOS and Linux, through a hard link or by moving it onto the output name during the run, too). A symlink at the output name is replaced, not written through, and a replaced file keeps its permissions. The image is written to a temporary file and renamed into place, so a failed run leaves no partial file.

`--timings` prints the time spent decoding, matching, composing and encoding.

### Saving a broken scroll in parts

```sh
stitch --parts joined shot*.png
```

This writes each consistent run of two or more selected shots to `joined/part-001.png`, `joined/part-002.png`, and so on. It lists the inputs of each part, any conflicting placements, and every shot left outside the parts (including duplicates and contained shots). Part numbers follow image content. Existing files are kept. Each part passes the same planner as `stitch -o`.

### When stitch refuses

If the shots do not form one continuous scroll, `stitch` writes nothing, exits with status 1 and names the pair it could not join:

```text
Error: cannot join a.png and b.png

Caused by:
    no confirmed overlap chain (inputs 1 and 2)
```

The usual causes are:

- an overlap too short to be sure of;
- a gap between two shots;
- two shots from different pages;
- shots taken at different zoom levels.

`stitch` would rather refuse than guess. Blank or low-entropy regions carry no anchor evidence, repetitive patterns (stripes, ruled backgrounds, repeating card layouts) are downweighted by inverse-frequency MDL scoring, and shifted near-identical layouts whose remaining differences scatter across the grid fail clean-core connectedness checks.

Text or cards that repeat identically can still fit at more than one offset; inverse-frequency MDL scoring prefers joins matching unique lines over repeating boilerplate, so include some distinctive content in the overlap to settle ambiguous repeats.

Size limits keep a hostile or broken file from exhausting memory:

- An input over 2^28 pixels (16384 x 16384) is refused before any pixel memory is allocated. Its header says how big it is, so a tiny file declaring a huge image is refused too.
- The output canvas may be at most four times the pixels of the shots placed on it, because shots shifted sideways in a long staircase can otherwise make a canvas that is mostly background. It may also be at most 2^28 pixels, so `stitch` can always read its own output again. `scan` reports a group over either limit as unjoinable, and still reports the other groups.
- Only regular files are read; a pipe or device named as a shot is refused.

## Scanning a folder

```sh
stitch scan ~/Desktop                    # print a report; writes nothing
stitch scan ~/Desktop --json             # the same report as JSON
stitch scan ~/Desktop --stitch ~/joined  # also write one PNG per group
```

`scan` reads every PNG directly inside the folder; it does not look in subfolders. It reports:

- **Groups:** shots that join into one scroll, listed in scroll order with each join's offset and how many rows matched.
- **Duplicates:** shots that are identical or nearly so (a moved cursor, a changed clock). Each set collapses onto a shot that matches all the others, chosen by content if several do. A chain of near duplicates in which no shot matches all the others (A is nearly B, B nearly C and C nearly D, and no other pair is near) is listed as ambiguous instead.
- **Contained shots:** shots that lie wholly inside another, such as a crop, or the inputs next to a stitched result.
- **Ambiguous shots:** a shot with two different continuations, a group in which two neighbouring shots disagree where they overlap, or a group whose shots could be laid out two ways by equally strong joins (text repeated exactly can do this). With `--stitch`, scan also looks for consistent parts within a rejected group and reports the original ambiguity.
- **Unjoinable groups:** shots that join pairwise but whose stitch plan fails, places a shot somewhere other than the pairwise joins do, or joins two shots on fewer than 12 rows. With `--stitch`, smaller runs can still pass these checks.
- **Weak matches and possible containments:** too little evidence to act on, or a shot that matches inside another but extends past its sides. They are listed so you can check them. Past ten weak matches the text report gives only their count; `--json` lists each one.
- **Skipped files:** a count of non-PNG files, and the names of PNGs that could not be read, with the reason (including images over the size limit). The other shots are still grouped.

Example:

```text
$ stitch scan shots
shots: 2 PNGs, 1 groups (skipped 0 non-PNG files, 0 unreadable)
group 1: 2 shots
  top.png
  bottom.png (dy=943 dx=-13, 700 of 6170 informative rows match)
```

Here `dy=943 dx=-13` means `bottom.png` starts 943 rows below the top of `top.png` and is shifted 13 columns to the left.

Group membership comes from image content. File names decide the order of the output and which of several identical copies is kept (the first name). Among near duplicates that each match all the others, content decides, so renaming shots never changes which groups form.

`scan` writes nothing unless you pass `--stitch <dir>`, which writes one `<first shot>-stitched.png` per group into that folder. It refuses to write into the scanned folder unless you also pass `--into-scanned-dir`, so the next scan won't find its own output. It never overwrites an existing file.

A folder scan accepts a join only when at least 12 rows match, while `stitch` with named files accepts 3. That is because a folder holds many unrelated pairs, and some will match a few rows by chance.

## Speed

Speed is the point of the project, and every change must keep or improve these numbers. They were measured on an Apple M5 Pro (15 cores), with a warm release build.

| Task | Median wall time |
|---|---|
| Reference pair, `stitch` | 48.2 ms (decode 9.4, match 22.8, compose 2.0, encode 10.7 ms) |
| Reference pair, the original uv/NumPy prototype | 7.58 s |
| `stitch scan` (99 PNGs, 98 valid) | 2.73 s (load about 196 ms, match about 2.54 s) |

For the pair, `stitch` ran over 10 runs via `bun scripts/bench.ts 10` (~157x faster than the 7.58 s prototype); the 99-PNG folder scan ran with `stitch scan --timings` on warm cache.

To repeat the pair timing:

```sh
cargo build --release --locked
bun scripts/bench.ts 10
```

To compare against the prototype, add its path after the round count, as in `bun scripts/bench.ts 10 path/to/prototype.py`.

The reference pair is `tests/fixtures/reference/{top,bottom}.png`, and it stitches to a 1988 × 2500 RGBA PNG of 1,923,653 bytes. The encoder uses the `png` crate's Fast setting (fdeflate).

## How it works

### Choices

- **A wrong image is the worst outcome.** `stitch` refuses when no chain of joins passes strict clean-core verification, and `--parts` writes only runs that pass both graph layout checks and full planning. A refusal or a shorter part costs a retake, while a wrong image can go unnoticed.
- **Order comes from content.** File names and timestamps decide nothing, because screenshot tools name files inconsistently and shots are often taken out of order. Ties break deterministically by content rank.
- **Shot pixels are copied cleanly.** Nothing is blended or generated. In an overlap, unperturbed cells match cleanly while localized hover badges, transient cards, scrollbars, and sticky edge bands are excised or repaired from clean donor frames via a flat 3-phase painter's plan (`BlitRect` strips -> clean-donor repairs -> canonical header/footer chrome). Uncovered margins take the first shot's background colour.
- **2D spatial decomposition over 1D row hashing.** A horizontal SIMD deadzone edge code suppresses sub-pixel gradient dithering so 2D micro-strip anchors vote directly for `(dy, dx)` shifts in one pass, and cell-level connectedness checks separate single compact transient/hollow-border hovers from shifted repeating cards (`order-history`).
- **Two-stage chrome & body consensus.** Fixed headers, footers, and sidebars repeated in every shot (shifted by window crops or animated inside sub-holes) appear at `window_peaks` offsets while body scroll appears at `body_peaks`, separating fixed chrome from scrolling body without stripping legitimate repeated passages prematurely.
- **Low-RAM representation & bounded search.** Large folder scans work from compact `CompactPlane` (`Y8` + packed `Cb4Cr4` + 2-bit edge codes) rather than keeping every full RGBA buffer resident, and chain/part searches stop at `SEARCH_LIMIT` (`2^20`).

### Steps

- **Signatures (`v2::sig`).** Each frame builds a `ShotV2` with 2D winnowed `Anchor64` (or `Anchor16` / narrow-frame fallback) strips, edge colour steps for solid bars, per-cell inverse frequencies, and a `CompactPlane`.
- **Direct 2D Hough voting (`v2::hough`).** Anchors vote directly for candidate `(dy, dx)` offsets (using a global inverted index across large folders and a prefix-hash fallback for narrow/short frames `< 96px` wide or `< 16px` tall).
- **Connectedness verifier & MDL ranking (`v2::verify`).** Each `(dy, dx)` candidate is checked on a coarse-then-exact cell grid. Diff cells are segmented into 8-connected components; at most optional scrollbar edges and compact localized perturbations (`<= 2` transient boxes) are excised while the clean core must match strictly, scored by inverse-frequency MDL.
- **Unified chrome & one-sided bar retry (`v2::chrome`).** Window peaks and boundary steps detect shifted headers/footers (including small animated sub-holes) and sidebars, guard against bar-on-bar overlaps, and retry one-sided bar trims when repeated edge passages overlap.
- **Chain ordering & `ComposePlan` (`v2::graph`, `v2::compose_plan`).** Pairwise joins assemble via content-deterministic Kruskal + DFS layout with fork/cycle/layout validation (`scan_v2` / `parts_v2`), harmonize per-shot chrome insets, pick clean repair donors, and emit a Kani-verified 3-phase `ComposePlan`.

The full rules are in `CLAUDE.md`.

## Development

```sh
cargo nextest run --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

Test fixtures are synthetic images built in the tests, plus the reference pair. Scripts are TypeScript run with `bun`.

### Browser captures

`scripts/capture.ts` captures a page in headless Chrome (Chromium on Linux) the way a person would: from a seed it picks the window size, 1x or 2x pixels, scrollbars, uneven scroll steps, a hover position and a region crop per shot. It records a full-page pixel reference with fixed elements hidden. The manifest records text from DOM Range rectangles after wrapping, and image, canvas and graphical SVG blocks separately. Inline fragments in one block share a line. Columns and controls with their own layout boxes keep separate lines. Pages mark each element fixed to the window with `data-fixed="header|footer|side|banner|modal"` and take `?seed=`.

```sh
cargo build --release --locked
bun scripts/capture.ts tests/web/article.html 5 /tmp/case-5
bun scripts/grade.ts /tmp/case-5
bun scripts/grade.ts /tmp/case-5 --text merged.txt
```

`grade.ts` stitches the shuffled shots and prints one JSON line. The pixel field `verdict` is `pass`, `refused-ok` (refused, and the shots really leave a gap or hide part of the page), `MISS` (refused, though the shots cover the page with enough shared rows; marked `borderline` when the evidence is thin, so check those by hand) or `WRONG` (an image that differs from the page with its header and footer drawn once, or any image for shots from two different pages).

Each manifest line has `text`, a `fixed` kind (null for scrolling content), and two device-pixel boxes written as `[left, top, right, bottom]` with exclusive right and bottom edges. `pageBox` locates the full line in the page. `expectedBox` locates its rectangle clipped to the union of the shot crops. A null box excludes the line from grading. Fixed observations name their source `shot`. Only the first header and last footer contribute fixed lines. The manifest stores lines by page top, then left.

`line_grade` counts expected lines as `present`, `missing`, `doubled`, `out_of_order` or `mixed`. Each defect names its zero-based expected line and text. The grader checks visible pixels at each recorded position. It searches the same columns for moved or extra copies where the output changed. A seam that reproduces the expected band passes. A damaged band is mixed when several shots together can supply its pixels and no single shot can. It tolerates RGB differences of up to 8 per channel and up to 0.5% differing judged pixels per line-box row. Non-text blocks and the pixel referee's masked margins are excluded. A line with no visible ink in the judged area is listed under `unjudged`. The line verdict is `no_image` for an expected stitch without output, `not_applicable` for a must-refuse case, and `unavailable` for a capture without line metadata.

With `--text`, `text_grade` compares a UTF-8 file containing one rendered line per physical line. It expects a line only when its full box fits inside the area judged by the image line grade. It lists partly visible lines under `partial` and fully masked lines under `unjudged`. It derives reading order from the page boxes. It groups vertically overlapping boxes into rows and reads each row left to right. Regions with separate columns read down each column before moving right. Columns with predominantly shared rows read across as a table.

The text comparison trims and collapses whitespace, skips empty lines, and preserves case and punctuation. It aligns the fully visible lines first, then accepts one optional exact match per partial line. It reports missing, doubled, and reordered lines, and lists unrecognized extra lines under `unexpected`. Text defect and visibility indices use the text reading order. Run `uv run scripts/test_line_grade.py` to exercise the line defects. Run `uv run scripts/check_round_lines.py round.jsonl` to identify cases where a successful stitch passes the pixel verdict and fails the image line check.

A folder holding two pages' captures (written with a prefix argument to `capture.ts`, and a different step seed for the second page so its shots fall elsewhere) is graded as must-refuse. A case is fair when consecutive shots share at least 30 rows that no header or footer covers, 6 of them informative by `stitch`'s rule.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
