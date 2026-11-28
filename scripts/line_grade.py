"""Compare occurrences in reading order, preserving repeated lines."""

from collections import Counter, defaultdict, deque
from functools import lru_cache
from statistics import median

import numpy as np
from ocr_layout import rows as ocr_rows
from PIL import Image

CHANNEL_TOLERANCE = 8
ROW_TOLERANCE = 0.005


def report(lines, positions, defects, extra=(), excluded=(), partial=()):
    # Each participant in an inversion is out of order. Equal heights may be
    # separate columns; their reading order is already part of the position.
    before = None
    for i in range(len(lines)):
        p = positions.get(i)
        if p is not None:
            if before is not None and p < before:
                defects.setdefault(i, "out_of_order")
            before = max(before, p) if before is not None else p
    after = None
    for i in reversed(range(len(lines))):
        p = positions.get(i)
        if p is not None:
            if after is not None and p > after:
                defects.setdefault(i, "out_of_order")
            after = min(after, p) if after is not None else p
    skipped = set(excluded) | {line["line"] for line in partial}
    counts = Counter(defects.get(i, "present") for i in range(len(lines)) if i not in skipped)
    return {
        "verdict": "WRONG" if defects or extra else "pass",
        "counts": {
            k: counts[k]
            for k in ("present", "missing", "doubled", "out_of_order", "mixed")
        },
        "defects": [
            {"line": i, "text": lines[i]["text"], "status": v}
            for i, v in sorted(defects.items())
        ],
        **({"unjudged": sorted(excluded)} if excluded else {}),
        **({"partial": list(partial)} if partial else {}),
        **({"unexpected": list(extra)} if extra else {}),
    }


def reading_order(lines):
    """Order overlapping rows and independent column regions using page boxes."""
    def box(i):
        return lines[i]["pageBox"]

    def rows(indices, overlap_quarters=0):
        grouped = []
        for i in sorted(indices, key=lambda i: (box(i)[1], box(i)[0])):
            _, top, _, bottom = box(i)
            height = bottom - top
            shared_height = min(end, bottom) - top if grouped else 0
            if shared_height > 0 and 4 * shared_height >= overlap_quarters * min(height, end - start):
                grouped[-1].append(i)
                start, end = top, min(end, bottom)
            else:
                grouped.append([i])
                start, end = top, bottom
        return grouped

    def by_columns(section):
        rhythm = rows((i for row in section for i in row), overlap_quarters=3)
        row_of = {i: n for n, row in enumerate(rhythm) for i in row}
        by_left = sorted(row_of, key=lambda i: box(i)[0])
        left_rows, right_rows = Counter(), Counter(row_of.values())
        shared = 0
        right_edge = 0
        split = None
        widest = 0
        for n, i in enumerate(by_left):
            left, _, right, _ = box(i)
            gap = left - right_edge
            # A gutter separates regions only if both sides have their own
            # vertical rhythm. Synchronized rows across it belong to a table.
            if (
                gap > widest
                and len(left_rows) >= 2
                and len(right_rows) >= 2
                and 3 * shared <= 2 * min(len(left_rows), len(right_rows))
                and max(left_rows) > min(right_rows)
                and max(right_rows) > min(left_rows)
            ):
                split, widest = n, gap
            row = row_of[i]
            if row not in left_rows and right_rows[row] > 1:
                shared += 1
            left_rows[row] += 1
            right_rows[row] -= 1
            if right_rows[row] == 0:
                del right_rows[row]
                if left_rows[row] > 1:
                    shared -= 1
            right_edge = max(right_edge, right)
        if split is None:
            return [i for row in section for i in sorted(row, key=lambda i: box(i)[0])]
        return by_columns(rows(by_left[:split])) + by_columns(rows(by_left[split:]))

    if not lines:
        return []
    height = median(box(i)[3] - box(i)[1] for i in range(len(lines)))
    left_edge = min(box(i)[0] for i in range(len(lines)))
    right_edge = max(box(i)[2] for i in range(len(lines)))
    ordered, section = [], []
    page_rows = rows(range(len(lines)))
    for n, row in enumerate(page_rows):
        row_left = min(box(i)[0] for i in row)
        row_right = max(box(i)[2] for i in row)
        row_top = min(box(i)[1] for i in row)
        row_bottom = max(box(i)[3] for i in row)
        gap_above = row_top - max(box(i)[3] for i in page_rows[n - 1]) if n else 0
        gap_below = min(box(i)[1] for i in page_rows[n + 1]) - row_bottom if n + 1 < len(page_rows) else 0
        # A full-width heading or an isolated navigation row ends a section.
        spans_page = (
            5 * max(box(i)[2] - box(i)[0] for i in row) >= 4 * (right_edge - left_edge)
            or (
                len(row) >= 3
                and 5 * (row_right - row_left) >= 4 * (right_edge - left_edge)
                and max(gap_above, gap_below) >= height
                and len(rows(row, overlap_quarters=3)) == 1
            )
        )
        if spans_page:
            ordered.extend(by_columns(section))
            section = []
            ordered.extend(sorted(row, key=lambda i: box(i)[0]))
        else:
            section.append(row)
    ordered.extend(by_columns(section))
    return [lines[i] for i in ordered]


def line_position(box, candidates):
    """Assign a line by geometry before comparing its text."""
    l, t, r, b = box
    best = None
    for i, (el, et, er, eb) in candidates:
        w = min(r, er) - max(l, el)
        h = min(b, eb) - max(t, et)
        if w <= 0 or h <= 0 or 2 * w < min(r - l, er - el) or 2 * h < min(b - t, eb - et):
            continue
        overlap = w * h
        union = (r - l) * (b - t) + (er - el) * (eb - et) - overlap
        match = (overlap / union, -abs(t + b - et - eb), -abs(l + r - el - er), -i)
        if best is None or match > best:
            best = match
    return -best[-1] if best else None


def text_visibility(lines, mask):
    visible, excluded, partial = set(), set(), []
    for i, line in enumerate(lines):
        l, t, r, b = line["expectedBox"]
        pl, pt, pr, pb = line["pageBox"]
        shown = np.count_nonzero(mask[t:b, l:r])
        if shown == 0:
            excluded.add(i)
        elif shown < (pr - pl) * (pb - pt):
            partial.append({"line": i, "text": line["text"]})
        else:
            visible.add(i)
    return visible, excluded, partial


def normal(value):
    return " ".join(value.split())


def score_text(lines, observations, visible, excluded, partial, *, whole_rows=False):
    from rapidfuzz.distance import Levenshtein

    bands = defaultdict(list)
    for i, line in enumerate(lines):
        if whole_rows or i not in excluded:
            l, t, r, b = line["expectedBox"]
            for band in range(t // 32, (b - 1) // 32 + 1):
                bands[band].append((i, (l, t, r, b)))
    positions, defects, extra = {}, {}, []
    reads = defaultdict(list)
    for j, item in enumerate(observations):
        l, t, r, b = (item[k] for k in ("left", "top", "right", "bottom"))
        candidates = set()
        for band in range(t // 32, (b - 1) // 32 + 1):
            candidates.update(bands.get(band, ()))
        i = line_position((l, t, r, b), candidates)
        key = normal(item["text"])
        if whole_rows and i in excluded:
            continue
        if i in visible:
            reads[i].append(key)
        if i is None or normal(lines[i]["text"]) != key:
            extra.append(key)
        elif i in positions:
            if i in visible:
                defects[i] = "doubled"
            else:
                extra.append(key)
        else:
            positions[i] = j

    for i in visible - positions.keys():
        defects[i] = "missing"
    grade = report(lines, {i: positions[i] for i in visible & positions.keys()}, defects, extra, excluded, partial)
    characters = edits = 0
    for i in visible:
        expected = normal(lines[i]["text"])
        seen = reads[i]
        characters += len(expected)
        edits += Levenshtein.distance(expected, seen[0] if seen else "") + sum(map(len, seen[1:]))
    grade.update(judged=len(visible), characters=characters, edits=edits)
    return grade


def text_grade(lines, observations, mask):
    lines = reading_order(lines)
    return score_text(lines, observations, *text_visibility(lines, mask))


def row_text_grade(lines, observations, mask):
    lines = reading_order(lines)
    visible, _, _ = text_visibility(lines, mask)
    boxes = [line["expectedBox"] for line in lines]
    expected, excluded = [], set()
    for row in ocr_rows(boxes):
        if not visible.issuperset(row):
            excluded.add(len(expected))
        left, top, right, bottom = zip(*(boxes[i] for i in row), strict=True)
        expected.append({
            "text": " ".join(normal(lines[i]["text"]) for i in row),
            "expectedBox": (min(left), min(top), max(right), max(bottom)),
        })
    return score_text(
        expected, observations, set(range(len(expected))) - excluded, excluded, (), whole_rows=True
    )


def line_mask(mask, blocks):
    mask = mask.copy()
    for block in blocks:
        if block["expectedBox"]:
            l, t, r, b = block["expectedBox"]
            mask[t:b, l:r] = False
    return mask


def agrees(actual, target, mask):
    return (
        actual.shape == target.shape
        and not (
            ((np.abs(actual - target).max(axis=2) > CHANNEL_TOLERANCE) & mask).sum(axis=1)
            > ROW_TOLERANCE * mask.sum(axis=1)
        ).any()
    )


def locate(out, target, mask, left, ys):
    """Search vertical offsets at the recorded columns. A candidate must
    agree across every judged row. Probe more pixels per row than the
    tolerance permits to differ, so a tolerated edit cannot hide a match."""
    h, w = mask.shape
    n = out.shape[0] - h + 1
    if n <= 0 or left + w > out.shape[1]:
        return []
    ys = ys[ys < n]
    if len(ys) == 0:
        return []
    # Rows with the greatest colour variation eliminate blank bands first.
    contrast = np.ptp(target, axis=1).max(axis=1)
    for y in np.argsort(contrast)[::-1]:
        xs = np.flatnonzero(mask[y])
        if not len(xs):
            continue
        colors = target[y, xs]
        background = np.median(colors, axis=0)
        strength = np.abs(colors - background).max(axis=1)
        budget = int(ROW_TOLERANCE * len(xs))
        if len(xs) <= budget:
            continue
        probes = xs[np.argsort(strength)[-(budget + 4) :]]
        hits = np.zeros(len(ys), dtype=np.int32)
        for x in probes:
            hits += np.abs(out[ys + y, left + x] - target[y, x]).max(axis=1) > CHANNEL_TOLERANCE
        ys = ys[hits <= budget]
        if len(ys) < 16:
            break
    return [int(y) for y in ys if agrees(out[y : y + h, left : left + w], target, mask)]


def image_grade(lines, expected, mask, out, case, shots, origin, scale):
    positions, defects = {}, {}
    found = {}
    excluded = set()

    @lru_cache(maxsize=4)
    def pixels(name):
        with Image.open(case / name) as image:
            return np.asarray(image.convert("RGB"))

    x0, y0 = origin
    # An extra occurrence must introduce pixels somewhere in its band. Restrict
    # the vertical search to bands touching such rows (and any added rows).
    h, w = min(len(out), len(expected)), min(out.shape[1], expected.shape[1])
    changed = np.ones(len(out), dtype=bool)
    for start in range(0, h, 256):
        rows = slice(start, min(h, start + 256))
        delta = np.abs(out[rows, :w] - expected[rows, :w]).max(axis=2)
        changed[rows] = ((delta > CHANNEL_TOLERANCE) & mask[rows, :w]).any(axis=1)
    prefix = np.insert(np.cumsum(changed), 0, 0)

    @lru_cache(maxsize=64)
    def changed_starts(height):
        return np.flatnonzero(prefix[height:] != prefix[:-height])

    def mixed(box, section, shown):
        # Each source explains only the pixels inside its own crop. A mix
        # needs their combined coverage and must have no single-shot match.
        if section.shape[:2] != shown.shape:
            return False
        l, t, r, b = box
        supplied = np.zeros_like(shown)
        budget = ROW_TOLERANCE * shown.sum(axis=1)
        for shot in shots:
            sx = l + (x0 - shot["left"]) * scale
            sy = t + (y0 - shot["y"] - shot["top"]) * scale
            xa, ya = max(0, -sx), max(0, -sy)
            xb = min(r - l, (shot["right"] - shot["left"]) * scale - sx)
            yb = min(b - t, (shot["bottom"] - shot["top"]) * scale - sy)
            if xa >= xb or ya >= yb:
                continue
            source = pixels(shot["file"])[sy + ya : sy + yb, sx + xa : sx + xb]
            matches = np.zeros_like(shown)
            matches[ya:yb, xa:xb] = (
                np.abs(section[ya:yb, xa:xb] - source).max(axis=2) <= CHANNEL_TOLERANCE
            )
            if ((shown & ~matches).sum(axis=1) <= budget).all():
                return False
            supplied |= matches
        return ((shown & ~supplied).sum(axis=1) <= budget).all()

    for i, line in enumerate(lines):
        l, t, r, b = line["expectedBox"]
        band = expected[t:b, l:r]
        shown = mask[t:b, l:r]
        if not shown.any() or not np.ptp(band[shown], axis=0).any():
            excluded.add(i)
            continue
        section = out[t:b, l:r]
        candidates = []
        if agrees(section, band, shown):
            candidates.append(t)
        for y in locate(out, band, shown, l, changed_starts(b - t)):
            if y == t:
                continue
            # Glyphs or suffixes already visible here in truth cannot be an
            # additional copy in the output, even if no DOM box names them.
            ref = expected[y : y + b - t, l:r]
            if ref.shape == band.shape:
                judged = shown & mask[y : y + b - t, l:r]
                if agrees(out[y : y + b - t, l:r], ref, judged):
                    continue
            candidates.append(y)
        if not candidates:
            defects[i] = "mixed" if mixed(line["expectedBox"], section, shown) else "missing"
            continue
        found[i] = [(y, l) for y in sorted(candidates, key=lambda y: abs(y - t))]

    # A short right-aligned label can match the suffix of a longer one.
    # Cropping and leading spaces also give the same glyphs different boxes.
    # Nested matches at one location describe one observed occurrence. Keep
    # the wider box first and allow for the one-row fractional rounding.
    by_row = defaultdict(list)
    canonical = {}
    widest_first = sorted(
        found, key=lambda i: lines[i]["expectedBox"][0] - lines[i]["expectedBox"][2]
    )
    for i in widest_first:
        l, t, r, b = lines[i]["expectedBox"]
        for match in found[i]:
            y, _ = match
            # Two nested DOM boxes can both match at their recorded positions.
            # Share a match only when interpreting a possible relocation.
            pos = next(
                (
                    key
                    for row in (y, y - 1, y + 1)
                    for left, right, height, anchored, key in by_row[row]
                    if left <= l and r <= right and abs(height - (b - t)) <= 1
                    and not (anchored and y == t)
                ),
                None,
            )
            if pos is None:
                pos = (i, y)
                by_row[y].append((l, r, b - t, y == t, pos))
            canonical[i, match] = pos
    owner, selected = {}, {}
    for i in sorted(widest_first, key=lambda i: len(found[i])):
        # Find an augmenting path, preferring the closest unused occurrence.
        queue = deque([i])
        prior = {i: None}
        while queue:
            current = queue.popleft()
            for match in found[current]:
                pos = canonical[current, match]
                other = owner.get(pos)
                if other is None:
                    while True:
                        owner[canonical[current, match]] = current
                        selected[current] = match
                        if prior[current] is None:
                            break
                        current, match = prior[current]
                    queue.clear()
                    break
                if other not in prior:
                    prior[other] = current, match
                    queue.append(other)
        if i not in selected:
            defects[i] = "missing"
    for i, (y, _) in selected.items():
        line = lines[i]
        t = line["expectedBox"][1]
        positions[i] = (line["pageBox"][1] + y - t, line["pageBox"][0])
    for i in widest_first:
        for match in found[i]:
            pos = canonical[i, match]
            if pos not in owner:
                defects[i] = "doubled"
                owner[pos] = i
    return report(lines, positions, defects, excluded=excluded)
