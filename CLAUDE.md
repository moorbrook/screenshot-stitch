# screenshot-stitch

Joins overlapping screenshots of one scrolling view (terminal output, agent transcripts, long pages) into one tall image. Speed is the point of the project: every change keeps or improves the measured time in the README.

## Behaviour

- Order comes from image content, never from file names or timestamps.
- A join of A then B places B's body at (dy, dx) in A's body (with no bars, frame and body are one). A's rows above B's body are kept, and B is drawn whole from its body down. B's pixels win in the overlap, so badges, cursors and hover marks at the bottom of A disappear, except chrome at B's top: a block of rows that differ between A and B and lies at the top of the overlap, or whose middle is in its upper half (a sticky header that changes from shot to shot), is drawn again from A over B. Overlays are drawn in reverse chain order, so the highest shot's clean rows land last.
- Widths and horizontal offsets may differ. The output canvas is the union box of all placed images; uncovered pixels take the background colour of the first image.
- A fixed header or footer repeated in every shot (status bar, prompt line, a site's top bar) appears once: the header from the first image, the footer from the last. Each region capture crops the window by its own edges, so each shot may show a different number of the bar's rows, shifted sideways.
- Evidence for an overlap counts only rows that are not a single colour, because blank rows match anything.
- Plain `stitch -o` refuses disconnected inputs with a message naming the pair. `--parts DIR` writes disjoint validated runs of at least two selected shots, numbers them by content and lists unused inputs.
- Untrusted sizes are checked before allocating: an image over `png_io::MAX_PIXELS` (2^28) is refused from its header, pixel, signature and canvas buffers are reserved fallibly, and the canvas is at most four times the pixels placed on it and at most `MAX_PIXELS`, checked in `plan` (so scan reports an over-limit group as unjoinable) and again in `compose`. Files are opened non-blocking and must be regular files.

## Text output

`stitch -o out.png --text out.txt` sends the composed pixels to local RapidOCR. The experimental OCR mode runs the bundled PP-OCRv6 tiny models in overlapping strips and keeps each detected box in the strip that owns its midpoint. Persistent gutters separate independent text columns. Each visual row within a column prints left to right as one UTF-8 line. The companion sidecar retains the row confidence and the original boxes for rows assembled from multiple reads. The engine and model setup is in the README.

## Matching rules

- Fixed bars (`src/bars.rs`, used by `plan`) are found per frame. Shifted: every frame shows the rows of one strip next to its inner edge, moved by up to `MAX_SHIFT` (64) rows and by any horizontal shift whose window shares half the narrower frame. Each frame is aligned against a reference (the frame showing most of the bar against the first frame in content order) by the longest run of equal rows from where both show the strip, trying every vertical shift with no horizontal shift or with the other bar's columns, and the shifts at which the first row of either frame that is not one colour in the window (within a third of the frame) lies on a row of the other; ties prefer the larger vertical shift, then the smaller horizontal one. The bar ends where the shortest run ends; a run that reaches the end of a frame's edge region shows one view (two shots at one scroll position) and does not end it. Every frame must show part of the bar, its rows must equal the reference's pixel for pixel, the rows compared must hold a row that is not one colour or one-colour rows of two colours, and a bar takes at most a third of a frame. Otherwise the aligned rule applies: compare the common left-aligned columns at each screen edge; for unequal widths, a uniformly coloured run must change colour at the scrolling body or contain a nonuniform row to distinguish it from the page background.
- For each pair, try every horizontal offset that shares at least half the narrower frame and at least two columns. Polynomial prefix hashes give the signature of every row over exactly those columns. Ignore single-colour windows.
- Rows that fit many shifts carry no position, so they neither vote nor count as evidence. That covers a row identical to the row above or below it (a border column beside blank body, a box edge), and a row that both frames hold and that fits more than 32 shifts: its count in one frame times its count in the other (zebra stripes, a ruled background, a dithered gradient that repeats every 8 rows). Rows that remain are the informative rows.
- Three matching informative rows are the minimum. At least 80% of the informative rows on each side of the overlap must match. Both frames must extend the scrolling view. These cutoffs allow small badges and hover effects while rejecting blank overlaps. A placement with at least 12 matching rows that fails the 80% rule is tried again without chrome: at the top of the lower frame's body and the bottom of the upper's (where the overlap ends there), a block of rows with no matching informative row, no taller than that frame's taller fixed bar. The informative rows set aside must be fewer than the matching rows.
- Prefer more matching rows, then a wider shared window, then the smaller downward step, then the smaller absolute horizontal shift (leftward on an exact tie). Choose the complete directed chain with the greatest sum of matching rows. Equal-scoring chains are ordered lexicographically by frame width and row signatures. The search drops a prefix that the unplaced frames can no longer complete (each needs a join in from the last placed frame or another unplaced one, and all but one a join out to another unplaced one), and refuses after `SEARCH_LIMIT` (2^20) prefixes.
- Capture enough shared text for the thresholds above. Repeated identical passages can admit several placements even with exact pixel comparisons.

## Prefilter

- Each signature keeps winnowed fingerprints of its rows. Every 128-column strip with a colour change is hashed, and each run of 64 strip starts selects its leftmost smallest hash. A row that has a neighbour and equals every neighbour it has is skipped.
- `pair()` tries only shifts with at least three fingerprint votes. Every shift at which the matcher can reach its three-row minimum gets them, provided its narrowest window (half the narrower frame) spans at least 191 columns. Below that, every shift is tried. The argument is in `src/prefilter.rs`; `matcher::tests` checks that results equal a full search.
- Scan reuses the same candidate horizontal shifts across all cuts of a pair. Before checking crops, it filters those shifts again: at least three nonuniform full-frame row windows must have equal hashes at one vertical displacement. Removing fixed bars can change the displacement relative to the body, but all matching rows still share one displacement in frame coordinates. The same filter runs on multi-shot plans.
- The selection is generic over strip width, window and hash, and the vote count over the gate width, so `prefilter::bounded` checks the argument's two steps exhaustively on the production code at small sizes. Every pair of 3-colour rows up to 7 pixels wide that share a span of at least W + K - 1 identical pixels with a colour change selects a common strip at the span's offset (K=3, W=2 and K=2, W=3, with the polynomial hash and with a colliding sum hash). Every pair of three-pick lists with three matches at one shift gives it three votes. Kani was tried here first; CBMC needed more than 8 GB beyond 4-pixel rows. These checks do not cover hash collisions in the matcher's own row comparison, so `matcher::tests` stays the end-to-end check.

## Model-checked code

- `place` (`src/lib.rs`), which turns a chain's joins (each an end row in the upper frame, a start row in the lower, a horizontal shift and a count of rows drawn again over the lower frame) into the canvas, placements and overlays, is checked with Kani for one, two and three frames with full-range sizes and joins: it refuses, or every placement and overlay lies inside its frame and the canvas and the placements tile the canvas height. `compose`'s indexing follows from those bounds (argued in `proofs`). Run `cargo kani --harness proofs::place` (under a minute each on node01; cap memory with `systemd-run --user --scope -p MemoryMax=8G`).
- Kani 0.68 cannot compile code that builds an `anyhow` error, so model-checked functions return plain errors and their callers convert.

## Scan rules

- Exact duplicates (identical signatures) and near duplicates (same size, at least 90% of informative rows identical at the same height) form clusters, the connected components of that relation. Near duplicates need not chain, so a cluster collapses onto a member that matches every other member (the first such member in content order); a cluster with no such member is ambiguous and leaves the graph. Names pick only which of several identical copies is kept (kata 4vng, zeye).
- Joins come from bodies cut at each pair's own aligned fixed bars, and need at least 12 matching rows. A passage repeated at the same screen rows of two shots looks like a fixed bar and can be their whole overlap (kata 74p2), so where the cut bodies give no join, the join is retried keeping one shot's bar at a time (the upper shot's footer, or the lower shot's header), and a placement counts as a join when, in frame rows, the lower shot starts inside the upper and extends below it. Rows that are bars in both shots stay cut, so shared chrome alone joins nothing. `plan` needs only 3, but a folder has many unrelated pairs. Weaker matches are listed and not acted on.
- Containment comes from whole frames, because a shot flush with its container's edge would otherwise be swallowed as a fixed bar. It needs 12 rows, 95% matched, and the inner shot's columns inside the outer's. Two shots of one size lie inside each other alike, so such a pair is compared in content order and reported with the first in content order inside, never by name, ties included. A contained shot leaves the graph. If it joins a shot its container neither joins nor contains, it is reported as ambiguous.
- Groups are connected components of the accepted joins. Each component is laid out along a spanning tree, and layout validation compares each shot with the next one in scroll order (shots starting at one height in content order) at the offset the layout implies: a neighbouring pair whose rows overlap is rejected when its body comparison finds at least 3 informative rows and fewer than 80% of them match, and the group is then ambiguous and is not joined. Fewer than 3 informative rows, or no overlap, passes. Validation does not compare shots that are not scroll-order neighbours. A join outside the spanning tree that disagrees with the layout and scores at least as much as the weakest tree join on the path between its shots also makes the group ambiguous: an equally strong tree would place them differently. Tree ties use content rank. An ambiguous group names all its shots. Pair discovery compares every pair of shots left after duplicates are removed, and the final plan has its own checks: every join at least 12 rows, and every shot where the layout places it. When writing parts, a rejected component is searched for disjoint directed paths. Each candidate must pass the same layout and plan checks as a whole group. The search prefers coverage, tries sources and nearest successors first, breaks ties by content, and retains the best verified cover after at most `SEARCH_LIMIT` path prefixes or two candidate validations per shot in the component. Each validation may replan the entire candidate. Folder writes keep the 12-row floor, and named files use three. A consistent group's reported order and joins come from `plan` on that group, whose body offsets are turned into frame rows with its per-frame headers.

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

Run each for about 10 minutes before landing a change to `matcher`, `prefilter`, `bars`, `scan` or `place`:

```sh
cd fuzz && cargo +nightly fuzz run -s none <target> -- -max_total_time=600
```

On macOS, `-s none` is required: AddressSanitizer deadlocks at start-up (it spins in `AsanInitFromRtl`), so a sanitized target never reaches its first input. On node01, the default sanitizer works. `cargo afl build --release --no-default-features --features afl` builds the same targets for AFL++.

### Browser captures

`scripts/capture.ts` and `scripts/grade.ts` capture synthetic pages in headless Chrome and grade the pixels against the page with its `[data-fixed]` elements hidden and its header and footer drawn once. The manifest records DOM line boxes in page and expected-image pixels. The image line grade checks bands at their expected positions and searches changed regions for moved or doubled lines. A correct seam through a line passes. A damaged line is mixed when several shots together supply the band and no single shot does.

Pass `--text <file>` to grade OCR. The text referee builds whole rows from the projected DOM boxes using the CLI's row and gutter rules before matching OCR output by position. It reports exact rows in order and character edits. The separate cell grade uses the original OCR boxes retained in the row sidecar.

Pass `--text <file>` to grade a merged transcript and its `.boxes.json` companion. The text grade assigns recognized lines by box overlap, compares their text, then checks reading order. It shares the image line mask and reports partly visible lines separately. It derives rows and columns from the manifest boxes. Run `uv run scripts/test_line_grade.py` to check both grades. Stitch failure classes also get a Rust test or a fuzz mode. Pages under `tests/web/` take `?seed=` and declare every element fixed to the window.

## Landing

Commit on `work/<issue>` in your own worktree, then `swarm pr <issue>` and `swarm land <issue>`. Kata project `screenshot-stitch`. No GitHub CI. Scripts are bun TypeScript; Python only through `uv run`.
