# screenshot-stitch

Joins overlapping screenshots of one scrolling view (terminal output, agent transcripts, long pages) into one tall image. Speed is the point of the project: every change keeps or improves the measured time in the README.

## Behaviour

- Order comes from image content, never from file names or timestamps.
- A join of A then B places B at (dy, dx) in A's frame. A's rows above dy are kept, and B is drawn whole below. B's pixels win in the overlap, so badges, cursors and hover marks at the bottom of A disappear.
- Widths and horizontal offsets may differ. The output canvas is the union box of all placed images; uncovered pixels take the background colour of the first image.
- A fixed header or footer repeated in every shot (status bar, prompt line) appears once: the header from the first image, the footer from the last.
- Evidence for an overlap counts only rows that are not a single colour, because blank rows match anything.
- Inputs that do not overlap are refused with a message naming the pair; nothing is written.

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
