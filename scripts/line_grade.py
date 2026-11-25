"""Compare occurrences in reading order, preserving repeated lines."""

from collections import Counter, defaultdict, deque
from functools import lru_cache

import numpy as np
from PIL import Image

CHANNEL_TOLERANCE = 8
ROW_TOLERANCE = 0.005


def report(lines, positions, defects, extra=(), excluded=()):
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
    counts = Counter(
        defects.get(i, "present") for i in range(len(lines)) if i not in excluded
    )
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
        **({"unexpected": list(extra)} if extra else {}),
    }


def text_grade(lines, text):
    normal = lambda s: " ".join(s.split())
    actual = defaultdict(deque)
    for n, line in enumerate(text.splitlines()):
        if key := normal(line):
            actual[key].append(n)
    positions, defects, last = {}, {}, {}
    for i, line in enumerate(lines):
        key = normal(line["text"])
        last[key] = i
        if actual[key]:
            positions[i] = actual[key].popleft()
        else:
            defects[i] = "missing"
    extra = []
    for key, matches in actual.items():
        if matches:
            if key in last:
                defects[last[key]] = "doubled"
            else:
                extra.extend([key] * len(matches))
    return report(lines, positions, defects, extra)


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


def image_grade(lines, blocks, expected, mask, out, case, shots, origin, scale):
    positions, defects = {}, {}
    found = {}
    excluded = set()

    @lru_cache(maxsize=4)
    def pixels(name):
        with Image.open(case / name) as image:
            return np.asarray(image.convert("RGB"))

    x0, y0 = origin
    for block in blocks:
        if block["expectedBox"]:
            l, t, r, b = block["expectedBox"]
            mask[t:b, l:r] = False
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
