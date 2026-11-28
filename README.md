# screenshot-stitch

`stitch` joins overlapping screenshots of one scrolling view, such as terminal output, an agent transcript or a long web page, into one tall PNG. It works out the order and the overlap from the pixels, so the shots can be given in any order under any names. `stitch scan` looks through a folder and reports which shots belong together.

## Install

Build with a current stable Rust toolchain (edition 2024):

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
- Make sure each shot shares several lines of text with the next one. As a guide, share twelve or more lines; blank rows don't count. In each of the two shots, at least 80% of the countable rows in the overlap must match, and the shots must share at least half the narrower one's width and at least two columns.

The shots may differ in width, and may be shifted sideways relative to each other, for example by a resized window or a scroll bar. The canvas covers every placed shot, and any part no shot covers is filled with the first shot's background colour.

A header or footer that appears in every shot appears once in the output. Examples are a status bar, a tab strip, a prompt line or a site's top bar. Shots cut out by hand with a region tool may each show a few more or fewer of the bar's rows, and start a few columns further left or right: the bar is found in each shot where it lies, as long as the shots' top (or bottom) edges differ by at most 64 rows. A bar is found by comparing rows inward from the screen edge, and it ends at the first row that differs between shots, so a header whose outermost row changes within the columns all shots share (a clock, say) is not found and repeats in the output. The header is taken from the first shot in scroll order, and the footer from the last.

Where two shots overlap, the lower shot takes over whole output rows from below its fixed header down. If it is narrower or shifted sideways, the side margins it leaves are filled with background, even where the shot above had pixels. A "↓ 25 lines" badge, a cursor or a hover mark near the bottom of one shot is replaced by the next shot's clean copy of those rows. Rows near the top of the lower shot that differ from the shot above, such as a sticky section header that changes from shot to shot, are drawn from the shot above instead, over its columns.

The output keeps the first input's colour profile (an sRGB chunk or an ICC profile) and physical pixel size when it has them.

`stitch` keeps an existing file at the `-o` name and refuses, unless you pass `--force` to replace it. It never overwrites one of its inputs, even with `--force`, whether you name it directly, through a symlink, or by a different spelling of its name (on macOS and Linux, through a hard link or by moving it onto the output name during the run, too). A symlink at the output name is replaced, not written through, and a replaced file keeps its permissions. The image is written to a temporary file and renamed into place, so a failed run leaves no partial file.

`--timings` prints the time spent decoding, matching, composing and encoding.

### Saving text with the image (experimental)

```sh
stitch -o page.png --text page.txt shot3.png shot1.png shot2.png
```

`--text` runs local OCR on the stitched image and writes one UTF-8 line
per visual row within a recognized column. Separate text columns read
down, then across. Boxes on one row join from left to right with spaces.
Aligned tables read across each whole row.
Small, clipped or stylized text can be missed or misread. `--force` applies
to all output files. The companion `page.txt.boxes.json` records each
row in the same order, with its text and pixel coordinates
(`left`, `top`, `right`, `bottom`). Right and bottom edges are exclusive.
The row's `confidence` is the lowest of its boxes' scores. Scores below 0.8
set `low_confidence`. A row assembled from multiple boxes also records
the original boxes and scores in `cells`.

To install the OCR dependencies on Linux or Apple Silicon macOS, install `uv` and run
this command from the source checkout while online:

```sh
uv run --script src/ocr.py --install
```

Stitch embeds the experimental PP-OCRv6 tiny detector and screen-trained
recognizer, with their dictionary. The OCR helper verifies each file's
SHA-256 before loading it. ONNX Runtime runs both models on the CPU.
Keep `uv` on `PATH` and its cache available for offline OCR. Image-only
stitching has no OCR dependencies.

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

`stitch` would rather refuse than guess. Blank rows are not counted as evidence, because they fit any offset. Nor is a row identical to the row above or below it (a box edge beside an empty area), or a row that both shots hold so often that it fits more than 32 offsets: its count in one shot times its count in the other (stripes, a ruled background, a dithered gradient). Two shots that share only such rows are refused.

Text that repeats exactly, such as the same log line printed many times, can fit at more than one offset. `stitch` then picks the placement with the most matching rows. Include some distinctive content in the overlap, such as a line that appears only once, to settle it.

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
  bottom.png (dy=943 dx=-13, 539 of 562 informative rows match)
```

Here `dy=943 dx=-13` means `bottom.png` starts 943 rows below the top of `top.png` and is shifted 13 columns to the left.

Group membership comes from image content. File names decide the order of the output and which of several identical copies is kept (the first name). Among near duplicates that each match all the others, content decides, so renaming shots never changes which groups form.

`scan` writes nothing unless you pass `--stitch <dir>`, which writes one `<first shot>-stitched.png` per group into that folder. It refuses to write into the scanned folder unless you also pass `--into-scanned-dir`, so the next scan won't find its own output. It never overwrites an existing file.

A folder scan accepts a join only when at least 12 rows match, while `stitch` with named files accepts 3. That is because a folder holds many unrelated pairs, and some will match a few rows by chance.

## Speed

Speed is the point of the project, and every change must keep or improve these numbers. They were measured on an MBP-M5Pro (Apple M5 Pro, 15 cores), with a warm release build.

| Task | Median wall time |
|---|---|
| Reference pair, `stitch` | 39.5 ms (decode 10.4, match 14.5, compose 0.7, encode 10.4 ms) |
| Reference pair, the original uv/NumPy prototype | 7.58 s |
| `stitch scan ~/Downloads`: 98 PNGs, 175 MP, 4,753 pairs | 0.62 s ± 0.03 s (load about 120 ms, match about 455 ms) |

For the pair, the two tools ran in 10 alternated rounds of one run each, so `stitch` is about 190 times faster. The scan was timed with hyperfine, over 10 warm runs.

To repeat the pair timing:

```sh
cargo build --release --locked
bun scripts/bench.ts 10
```

To compare against the prototype, add its path after the round count, as in `bun scripts/bench.ts 10 path/to/prototype.py`.

The reference pair is `tests/fixtures/reference/{top,bottom}.png`, and it stitches to a 1988 × 2500 RGBA PNG of 1,900,226 bytes. The encoder uses the `png` crate's Fast setting (fdeflate).

## How it works

### Choices

- **A wrong image is the worst outcome.** `stitch` refuses when no chain of joins passes every check below, and `--parts` writes only runs that pass them. A refusal or a shorter part costs a retake, while a wrong image can go unnoticed. Exactly repeated text can still admit several placements that all pass; `stitch` then picks by score and the tie-breakers in `CLAUDE.md`, so a long repeated passage is worth checking by eye.
- **Order comes from content.** File names and timestamps decide nothing, because screenshot tools name files inconsistently and shots are often taken out of order.
- **Shot pixels are copied, never blended.** Nothing is inpainted or generated, so the output never shows text that no shot showed. The only pixels not taken from a shot are the uncovered margins left by different widths or sideways shifts, which take the first shot's background colour.
- **The unit of evidence is a pixel row, compared by hash with no tolerance.** Screen text usually renders identically wherever it scrolls, so a row of one shot either equals a row of another or it does not. Rows are compared through 64-bit polynomial hashes over the shared columns, which makes comparisons cheap and leaves no tolerance to tune. Two different rows that collide would count as a match.
- **A join maximises agreement, not overlap.** The best placement has the most matching rows that carry position, and at least 80% of the countable rows in the overlap must match. Maximising the shared area alone would favour blank or repeated content, where everything matches. A longest-contiguous-block rule breaks on a single badge row and is fooled by a repeated passage. Counting matches anywhere in the overlap tolerates badges and hover marks. On a 98-shot capture of a terminal session, a true overlap matches about 97% of its rows and a chance one about 11–15%, so the 80% floor sits well between them. A placement with at least 12 matching rows that misses the floor is tried again with a block of unmatched chrome set aside at the overlap's edges (a sticky header that changes between shots); the 80% then applies to the rows left.
- **Rows that fit many shifts are not evidence.** Blank rows and a row equal to its neighbour carry no position. Nor does a row held by both frames whose count in one times its count in the other exceeds 32 (zebra stripes, ruled backgrounds). Such rows neither vote nor count; a row repeated a few times still does.
- **Fixed bars are found first.** A pinned header, footer or prompt matches at offset 0 in every pair and would otherwise outvote the real offset.
- **Speed comes from pruning.** Where the narrowest shared window is at least 191 columns wide, fingerprints shortlist only the horizontal shifts that can reach the three-row minimum; exhaustive checks at small sizes prove this, and tests compare it with a full search. Narrower windows try every shift. The chain search drops prefixes that the remaining shots cannot complete and prefixes that cannot beat the best chain found. It is not lossless past `SEARCH_LIMIT` (2^20 prefixes): there it refuses rather than guess.

### Steps

- **Signatures.** Each shot is decoded once into polynomial prefix hashes of its rows. From these, any row's hash over any range of columns takes constant time, and the pixels can be dropped.
- **Fixed bars.** Rows that are the same at the top or bottom of every shot, allowing each shot its own crop, are set aside as the header or footer. A sticky header or a fade next to a bar that changes between shots is not counted against a join that many rows confirm.
- **Shortlist.** Winnowed fingerprints of 128-column strips shortlist the horizontal shifts worth trying. Tests check that the shortlist never changes a result compared with trying every shift.
- **Pair matching.** At each candidate shift, matching row hashes vote for a vertical offset. A placement needs at least 3 matching rows, and at least 80% of the countable rows on each side must match.
- **Ordering.** The order is the chain of placements with the most matching rows in total. The search stops early when the shots left cannot complete a chain.
- **Scan groups.** A scan joins pairs into groups, lays each group out along its strongest joins, and checks each shot against the next one in scroll order at the offset the layout implies. The final stitch plan must place every shot where the layout does.
- **Parts.** When the whole set cannot join, `--parts` and `scan --stitch` search, within a budget, for the disjoint set of runs that places the most shots, and keep branches that disagree apart. Every written part passes the same planner as a full stitch. A shot or a whole branch can be left out; the output lists every unused shot.

The full rules are in `CLAUDE.md`.

## Development

```sh
cargo nextest run --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

Test fixtures are synthetic images built in the tests, plus the reference pair. Install the OCR dependencies before running the tests. Browser capture scripts are TypeScript run with `bun`.

### Rebuilding the screen OCR experiments

Use node01 with Chromium, Bun, and `uv`. Keep the capture data, PaddleOCR
sources, and all model files outside the repository. The training scripts
use the CPU and an inline `uv` dependency list.

1. Extract [PaddleOCR v3.7.0](https://github.com/PaddlePaddle/PaddleOCR/releases/tag/v3.7.0)
   and download the official PP-OCRv6 tiny
   [detector checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_det_pretrained.pdparams)
   and
   [recognizer checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams).
2. Point `data` at an empty directory outside the repository. Run
   `bash src/ocr_training/render.sh "$data" scale 12`. Adjust the last argument
   for the host's available memory. The script captures ten training
   scenarios at 40 seeds each, with two pages per CI rerun case. Synthetic
   pages add code, diff signs, and controls in light and dark themes at 1×
   and 2×. Fontconfig excludes Liberation Serif from training renders.
3. Point `paddleocr` at the extracted source and `det_stock` and `rec_stock`
   at the downloaded checkpoints. Train the detector. The validation
   scorer reads fixed shots from the separate renders of sticky-table,
   review-diff, progress-article, and the alternate refuse-chat-branches
   page. The validation renders also exclude Liberation Serif.
   Training stops after three evaluations without a higher exact line count.

```sh
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export POLYGRAPHY_AUTOINSTALL_DEPS=0
uv run src/ocr_training/train.py det "$paddleocr" "$det_stock" "$data" "$data/det/model" \
  --r1d-validation "$data/validation" --serif-augmentation --steps 20000 --evaluate 200 \
  --batch 4 --tile 512 --lr 0.00015 > "$data/det.jsonl"
step=$(jq -ser 'map(select(has("validation"))) | max_by([.validation.exact, -.step]) | .step' "$data/det.jsonl")
det="$data/det/model-$step.onnx"
```

4. Use the selected detector to produce recognizer crops on the training
   renders. Train the recognizer with those crops and the rendered labels.
   The recognizer logs both checkpoint selection scores and paired scores
   for Nimbus Roman and Liberation Serif.

```sh
uv run src/ocr_training/detected_crops.py "$data" "$det" "$data/detected" --jobs 6 --training-only
uv run src/ocr_training/train.py rec "$paddleocr" "$rec_stock" "$data" "$data/rec/model" \
  --r1d-validation "$data/validation" --validation-detector "$det" --serif-augmentation \
  --detected-crops "$data/detected" --steps 30000 --evaluate 500 --batch 24 --lr 0.0002 \
  > "$data/rec.jsonl"
```

The training commands write an ONNX file beside every scored checkpoint.
Select the recognizer with the same `jq` command applied to `rec.jsonl`.
To train the small recognizer, use a separate output path, the [small
recognizer checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams),
and `--size small --evaluate 250 --batch 16 --lr 0.00002`. The default
`stitch --text` install uses the bundled models described above.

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

With `--text`, `text_grade` compares whole output rows to rows built independently from the projected DOM boxes. It applies the same column and row rules as the CLI. A truth row is judged when every member is fully visible. `cell_grade` scores the original OCR boxes in the companion sidecar against individual DOM boxes and reports partial and masked cells.

Both text grades match by position before comparing case and punctuation, with whitespace collapsed. They report missing, doubled and out-of-order units, character edits, and unmatched output under `unexpected`. Run `uv run scripts/test_line_grade.py` to exercise the line defects. Run `uv run scripts/check_round_lines.py round.jsonl` to identify cases where a successful stitch passes the pixel verdict and fails the image line check.

A folder holding two pages' captures (written with a prefix argument to `capture.ts`, and a different step seed for the second page so its shots fall elsewhere) is graded as must-refuse. A case is fair when consecutive shots share at least 30 rows that no header or footer covers, 6 of them informative by `stitch`'s rule.
