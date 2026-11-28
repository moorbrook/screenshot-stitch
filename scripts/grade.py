# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow", "rapidfuzz"]
# ///
"""Judge one captured case (see capture.ts). Prints one JSON line.

Usage: grade.py <case dir> <expect: stitch|refuse> <stitched|refused|error> [stitched.png] [--text file]

Fairness: shots sorted down the page, each consecutive pair (a shot inside
another adds nothing) must share MIN_UNCOVERED page rows that no header,
footer or modal covers in either shot, MIN_INFORMATIVE of them carrying
position by stitch's rule, and every page row in the shots' span
must be shown in some shot outside its banners, headers, footers and modals.

Expected image, over the union of the shots' regions: the page with its
fixed elements hidden (truth.png), the header once from the topmost shot and
the footer once from the bottommost. Side columns (and a visible scrollbar)
are masked where a shot drew them: their drawing rule is undecided (kata
5w25).

Columns outside the crop of the shot a row comes from take stitch's
background fill and are not judged.

Verdicts: pass; refused-ok (refused an unfair case); MISS (refused a fair
case; marked borderline when the pair with least evidence has under twice
MIN_INFORMATIVE rows, since fairness only approximates stitch's rules); WRONG (an image for a must-refuse case, a size mismatch, more than
MAX_DIFF_SHARE of the unmasked rows differing, or a run of MAX_RUN CSS rows
differing); error (stitch failed for another reason than refusing to join)."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from line_grade import image_grade, line_mask, row_text_grade, text_grade
from PIL import Image

MIN_UNCOVERED = 30  # CSS rows
MIN_INFORMATIVE = 6  # of those, rows that carry position (stitch needs 3)
MAX_DIFF_SHARE = 0.02
MAX_RUN = 12  # CSS rows: a differing block this tall is wrong
BARS = {"header", "footer", "modal"}
HIDES = {"header", "footer", "modal", "banner"}

cli = argparse.ArgumentParser()
cli.add_argument("case", type=Path)
cli.add_argument("expect")
cli.add_argument("outcome")
cli.add_argument("stitched", nargs="?")
cli.add_argument("--text", type=Path)
args = cli.parse_args()
case, expect, outcome, stitched = args.case, args.expect, args.outcome, args.stitched
code = {"stitched": 0, "refused": 1}.get(outcome)
manifests = sorted(case.glob("*manifest.json"))
result: dict = {"case": case.name, "expect": expect, "outcome": outcome}


def verdict(v: str, **extra) -> None:
    result.update(extra, verdict=v)
    print(json.dumps(result))
    sys.exit(0)


m = json.loads(manifests[0].read_text())
lines = [line for line in m.get("lines", []) if line["expectedBox"]]
result["line_grade"] = {"verdict": "unavailable" if "lines" not in m else
                        "not_applicable" if expect == "refuse" else "no_image"}
if args.text and (expect == "refuse" or "lines" not in m):
    cli.error("--text requires one expected page with DOM line truth")

if code is None and not args.text:
    verdict("error", why="stitch failed without refusing to join")


if expect == "refuse":
    verdict("pass" if code != 0 else "WRONG", why=None if code != 0 else "stitched a must-refuse case")

s = m["scale"]
shots = m["shots"]


def clip(shot: dict, r: dict) -> tuple[int, int, int, int] | None:
    """A fixed rectangle inside the shot's crop, in window CSS pixels, rounded
    outward to whole pixels (edges can be fractional); None when it misses."""
    top = max(math.floor(r["y"]), shot["top"])
    bottom = min(math.ceil(r["y"] + r["h"]), shot["bottom"])
    left = max(math.floor(r["x"]), shot["left"])
    right = min(math.ceil(r["x"] + r["w"]), shot["right"])
    return (top, bottom, left, right) if top < bottom and left < right else None


def covered(shot: dict, kinds: set) -> list[tuple[int, int]]:
    """Page-row spans the shot's fixed elements of these kinds cover."""
    spans = []
    for r in shot["fixed"]:
        c = clip(shot, r) if r["kind"] in kinds else None
        if c is not None:
            spans.append((shot["y"] + c[0], shot["y"] + c[1]))
    return spans


def rows(shot: dict) -> tuple[int, int]:
    return shot["y"] + shot["top"], shot["y"] + shot["bottom"]


truth = np.asarray(Image.open(case / f"{manifests[0].name.removesuffix('manifest.json')}truth.png").convert("RGB"), dtype=np.int16)


def visible_band(lo: int, hi: int, x0: int, x1: int, pair: tuple[dict, ...]) -> np.ndarray:
    """Truth over page rows lo..hi and columns x0..x1 as the pair's shots both
    show it: a pixel a side column hides in either shot takes the colour of
    the row's first shown pixel, so it neither adds nor removes a change."""
    band = truth[lo * s : hi * s, x0 * s : x1 * s].copy()
    hidden = np.zeros(band.shape[:2], dtype=bool)
    for t in pair:
        for r in t["fixed"]:
            c = clip(t, r) if r["kind"] == "side" else None
            if c is None or c[3] <= x0 or c[2] >= x1:
                continue
            ra, rb = (t["y"] + c[0] - lo) * s, (t["y"] + c[1] - lo) * s
            hidden[max(ra, 0) : max(rb, 0), (max(c[2], x0) - x0) * s : (min(c[3], x1) - x0) * s] = True
    for y in np.flatnonzero(hidden.any(axis=1)):
        shown = np.flatnonzero(~hidden[y])
        band[y, hidden[y]] = band[y, shown[0]] if shown.size else 0
    return band


def informative(pair: tuple[dict, dict], lo: int, hi: int, free: np.ndarray, x0: int, x1: int) -> int:
    """Uncovered page rows lo..hi that carry position, by stitch's own rules
    on what both shots show: not one colour over the shared columns, not
    equal to the row above or below, and not a row both shots hold that
    repeats more than 32 times in either one's body."""
    base = max(lo - 1, 0)
    band = visible_band(base, hi + 1, x0, x1, pair)
    if band.shape[0] < 3 or band.shape[1] < 2:
        return 0
    flat = band.reshape(band.shape[0], -1)
    uniform = (band == band[:, :1]).all(axis=(1, 2))
    same_prev = np.zeros(len(flat), dtype=bool)
    same_prev[1:] = (flat[1:] == flat[:-1]).all(axis=1)
    same_next = np.zeros(len(flat), dtype=bool)
    same_next[:-1] = same_prev[1:]
    keep = ~uniform & ~same_prev & ~same_next
    first = (lo - base) * s
    rows_px = keep[first : first + (hi - lo) * s].copy()
    counts = []
    for t in pair:
        a, b = rows(t)
        body = np.ones(b - a, dtype=bool)
        for c0, c1 in covered(t, BARS):
            body[max(c0 - a, 0) : max(min(c1, b) - a, 0)] = False
        c: dict[bytes, int] = {}
        for i, row in enumerate(visible_band(a, b, x0, x1, pair)):
            if body[i // s]:
                k = row.tobytes()
                c[k] = c.get(k, 0) + 1
        counts.append(c)
    for i, row in enumerate(band[first : first + rows_px.size]):
        k = row.tobytes()
        if counts[0].get(k, 0) and counts[1].get(k, 0) and max(counts[0][k], counts[1][k]) > 32:
            rows_px[i] = False
    free_px = np.repeat(free, s)[: rows_px.size]
    return int((rows_px & free_px).sum() // s)


# Fairness.
order = sorted(shots, key=lambda t: (rows(t)[0], -rows(t)[1]))
narrowest = None
evidence = None
reach_shot = order[0]
for t in order[1:]:
    if rows(t)[1] <= rows(reach_shot)[1]:
        continue
    lo, hi = rows(t)[0], rows(reach_shot)[1]
    free = np.ones(max(hi - lo, 0), dtype=bool)
    for a, b in covered(t, BARS) + covered(reach_shot, BARS):
        free[max(a - lo, 0) : max(min(b, hi) - lo, 0)] = False
    n = int(free.sum())
    narrowest = n if narrowest is None else min(narrowest, n)
    sx0, sx1 = max(t["left"], reach_shot["left"]), min(t["right"], reach_shot["right"])
    # Evidence needs both shots to show a row: a banner in either hides it.
    seen = free.copy()
    for u in (t, reach_shot):
        for r in u["fixed"]:
            c = clip(u, r) if r["kind"] == "banner" else None
            if c is not None and c[2] < sx1 and c[3] > sx0:
                seen[max(u["y"] + c[0] - lo, 0) : max(min(u["y"] + c[1], hi) - lo, 0)] = False
    k = informative((t, reach_shot), lo, hi, seen, sx0, min(sx1, truth.shape[1] // s)) if hi > lo else 0
    evidence = k if evidence is None else min(evidence, k)
    reach_shot = t
y0 = min(rows(t)[0] for t in shots)
y1 = max(rows(t)[1] for t in shots)
# The topmost shot's header and the bottommost's footer are where the output
# draws them, so the rows under them count as shown.
first = min(shots, key=lambda t: rows(t)[0])
last = max(shots, key=lambda t: rows(t)[1])
shown = np.zeros(y1 - y0, dtype=bool)
for t in shots:
    a, b = rows(t)
    seen = np.ones(b - a, dtype=bool)
    kinds = HIDES - ({"header"} if t is first else set()) - ({"footer"} if t is last else set())
    for c, d in covered(t, kinds):
        seen[max(c - a, 0) : max(min(d, b) - a, 0)] = False
    shown[a - y0 : b - y0] |= seen
hidden_rows = int((~shown).sum())
fair = (
    narrowest is not None
    and narrowest >= MIN_UNCOVERED
    and evidence is not None
    and evidence >= MIN_INFORMATIVE
    and hidden_rows == 0
)
if code is not None:
    result.update(narrowest_uncovered=narrowest, least_informative=evidence, rows_never_shown=hidden_rows, fair=fair)

def no_image_verdict():
    if code is None:
        verdict("error", why="stitch failed without refusing to join")
    # Fairness approximates stitch's evidence rules; a MISS with little
    # evidence is marked for a look before it counts against the stitcher.
    verdict("MISS" if fair else "refused-ok", borderline=fair and evidence is not None and evidence < 2 * MIN_INFORMATIVE)


if code != 0 and not args.text:
    no_image_verdict()

# Expected image.
x0 = min(t["left"] for t in shots)
x1 = max(t["right"] for t in shots)
H, W = (y1 - y0) * s, (x1 - x0) * s
expected = np.zeros((H, W, 3), dtype=np.int16)
mask = np.ones((H, W), dtype=bool)
th, tw = truth.shape[:2]
part = truth[y0 * s : min(y1 * s, th), x0 * s : min(x1 * s, tw)]
expected[: part.shape[0], : part.shape[1]] = part
mask[:, part.shape[1] :] = False  # beyond the page (a scrollbar column)
mask[part.shape[0] :, :] = False


def paste(shot: dict, kind: str) -> None:
    img = np.asarray(Image.open(case / shot["file"]).convert("RGB"), dtype=np.int16)
    for r in shot["fixed"]:
        c = clip(shot, r) if r["kind"] == kind else None
        if c is None:
            continue
        ra, rb, ca, cb = c
        src = img[(ra - shot["top"]) * s : (rb - shot["top"]) * s, (ca - shot["left"]) * s : (cb - shot["left"]) * s]
        ty, tx = (shot["y"] + ra - y0) * s, (ca - x0) * s
        expected[ty : ty + src.shape[0], tx : tx + src.shape[1]] = src
        mask[ty : ty + src.shape[0], tx : tx + src.shape[1]] = True


# Each output row comes from one shot (the lowest-starting shot that holds
# it, as later shots are drawn whole from where they start); columns outside
# that shot's crop take stitch's background fill, which is not judged.
def body_start(t: dict) -> int:
    """Where a shot starts supplying rows: below a header at its top, which
    stitch keeps only from the first shot."""
    start = rows(t)[0]
    if t is not first:
        for c0, c1 in sorted(covered(t, {"header"})):
            if c0 <= start < c1:
                start = c1
    return start


def owner_of(r: int) -> dict | None:
    holders = [t for t in shots if body_start(t) <= r < rows(t)[1]] or [t for t in shots if rows(t)[0] <= r < rows(t)[1]]
    return max(holders, key=body_start, default=None)


for r in range(y0, y1):
    owner = owner_of(r)
    if owner is not None:
        mask[(r - y0) * s : (r - y0 + 1) * s, : (owner["left"] - x0) * s] = False
        mask[(r - y0) * s : (r - y0 + 1) * s, (owner["right"] - x0) * s :] = False
paste(first, "header")
paste(last, "footer")
# A side column is masked only in the rows its shot supplies.
for t in shots:
    for r in t["fixed"]:
        c = clip(t, r) if r["kind"] == "side" else None
        if c is None:
            continue
        ra, rb, ca, cb = c
        for page_row in range(t["y"] + ra, t["y"] + rb):
            if owner_of(page_row) is t:
                mask[(page_row - y0) * s : (page_row - y0 + 1) * s, (ca - x0) * s : (cb - x0) * s] = False

judged_lines = line_mask(mask, m["blocks"]) if "lines" in m else None
out = np.asarray(Image.open(stitched).convert("RGB"), dtype=np.int16) if code == 0 else None


def text_scores(path, lines, line_pixels):
    sidecar = path.with_name(path.name + ".boxes.json")
    try:
        observations = json.loads(sidecar.read_text(encoding="utf8"))
    except FileNotFoundError:
        unavailable = {"verdict": "unavailable", "why": "no sidecar"}
        return unavailable, unavailable
    if not isinstance(observations, list):
        cli.error("OCR sidecar must contain a list of line boxes")

    height, width = line_pixels.shape

    def validate_box(item):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            cli.error("OCR line box requires text")
        coords = [item.get(k) for k in ("left", "top", "right", "bottom")]
        if any(type(n) is not int for n in coords):
            cli.error("OCR line box requires integer coordinates")
        l, t, r, b = coords
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            cli.error("OCR line box lies outside the expected image")

    cells = []
    for item in observations:
        validate_box(item)
        pieces = item.get("cells", [item])
        if not isinstance(pieces, list) or not pieces:
            cli.error("OCR row cells must be a nonempty list")
        for cell in pieces:
            validate_box(cell)
        if " ".join(cell["text"] for cell in pieces) != item["text"]:
            cli.error("OCR row cells do not match the row text")
        cells.extend(pieces)
    if [item["text"] for item in observations] != path.read_text(encoding="utf8").splitlines():
        cli.error("OCR sidecar text does not match the transcript")
    return row_text_grade(lines, observations, line_pixels), text_grade(lines, cells, line_pixels)


if args.text and out is not None and out.shape[:2] != (H, W):
    result["text_grade"] = {"verdict": "unavailable", "why": "size"}
    result["cell_grade"] = result["text_grade"]
elif args.text:
    result["text_grade"], result["cell_grade"] = text_scores(args.text, lines, judged_lines)
if code != 0:
    no_image_verdict()

result.update(stitched=[out.shape[1], out.shape[0]], expected=[W, H])
if judged_lines is not None:
    result["line_grade"] = image_grade(lines, expected, judged_lines, out, case, shots, (x0, y0), s)
if out.shape[:2] != (H, W):
    verdict("WRONG", why="size")
bad = (np.abs(out - expected).max(axis=2) > 8) & mask
# Each row's share of its judged pixels; rows with none are not judged.
judged = mask.sum(axis=1)
bad_row = (judged > 0) & (bad.sum(axis=1) > 0.005 * np.maximum(judged, 1))
bad_rows = np.flatnonzero(bad_row)
# Hover marks are short runs of rows; a misplaced shot, a repeated bar or a
# leftover banner is a long one.
edges = np.flatnonzero(np.diff(np.concatenate(([0], bad_row.astype(np.int8), [0]))))
runs = edges[1::2] - edges[0::2]
longest = int(runs.max()) if runs.size else 0
share = bad_rows.size / max(H, 1)
result.update(diff_rows=int(bad_rows.size), longest_run=longest, first_diff_row=int(bad_rows[0]) if bad_rows.size else None)
if longest >= MAX_RUN * s:
    verdict("WRONG", why="a differing block")
verdict("pass" if share <= MAX_DIFF_SHARE else "WRONG", why=None if share <= MAX_DIFF_SHARE else "pixels")
