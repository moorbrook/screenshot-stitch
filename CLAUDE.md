# screenshot-stitch

Joins overlapping screenshots of one scrolling view (terminal output, agent transcripts, long pages) into one tall image. Speed is the point of the project: every change keeps or improves the measured time in the README.

## Behaviour

- Order comes from image content, never from file names or timestamps.
- A join of A then B places B at (dy, dx) in A's frame. A's rows above dy are kept, and B is drawn whole below. B's pixels win in the overlap, so badges, cursors and hover marks at the bottom of A disappear.
- Widths and horizontal offsets may differ. The output canvas is the union box of all placed images; uncovered pixels take the background colour of the first image.
- A fixed header or footer repeated in every shot (status bar, prompt line) appears once: the header from the first image, the footer from the last.
- Evidence for an overlap counts only rows that are not a single colour, because blank rows match anything.
- Inputs that do not overlap are refused with a message naming the pair; nothing is written.

## Matching rules

- Compare the common left-aligned columns at each screen edge to find the fixed bars. For unequal widths, a uniformly coloured run must change colour at the scrolling body or contain a nonuniform row to distinguish it from the page background.
- For each pair, try every horizontal offset that shares at least half the narrower frame and at least two columns. Polynomial prefix hashes give the signature of every row over exactly those columns. Ignore single-colour windows.
- Rows that fit many shifts carry no position, so they neither vote nor count as evidence. That covers a row identical to the row above or below it (a border column beside blank body, a box edge), and a row that both frames hold and that repeats more than 32 times in either one (zebra stripes, a ruled background). Rows that remain are the informative rows.
- Three matching informative rows are the minimum. At least 80% of the informative rows on each side of the overlap must match. Both frames must extend the scrolling view. These cutoffs allow small badges and hover effects while rejecting blank overlaps.
- Prefer more matching rows, then a wider shared window, then the smaller downward step, then the smaller absolute horizontal shift (leftward on an exact tie). Choose the complete directed chain with the greatest sum of matching rows. Equal-scoring chains are ordered lexicographically by frame width and row signatures.
- Capture enough shared text for the thresholds above. Repeated identical passages can admit several placements even with exact pixel comparisons.

## Reference pair

`tests/fixtures/reference/{top,bottom}.png` (1975x1872 and 1987x1557, RGBA, sRGB, 72 dpi). Correct join: bottom at dy=943, dx=-13 (bottom column c lies on top column c-13). 876 of the 929 overlap rows are identical in RGB; the rest are a "↓ 25 lines" badge in the last 52 rows of the top image and one hover underline at overlap row 692. Output is 1988x2500.

## Build and test

```sh
cargo nextest run --locked --no-run
cargo nextest run --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

## Landing

Commit on `work/<issue>` in your own worktree, then `swarm pr <issue>` and `swarm land <issue>`. Kata project `screenshot-stitch`. No GitHub CI. Scripts are bun TypeScript; Python only through `uv run`.
