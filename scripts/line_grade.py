"""Compare occurrences in reading order, preserving repeated lines."""

from collections import Counter, defaultdict, deque
from functools import lru_cache

import numpy as np
from PIL import Image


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
            ((np.abs(actual - target).max(axis=2) > 8) & mask).sum(axis=1)
            > 0.005 * mask.sum(axis=1)
        ).any()
    )


def locate(out, target, mask, left):
    """Search vertical offsets at the recorded columns. A candidate must
    agree across every judged row. Probe more pixels per row than the
    tolerance permits to differ, so a tolerated edit cannot hide a match."""
    h, w = mask.shape
    n = out.shape[0] - h + 1
    if n <= 0 or left + w > out.shape[1]:
        return []
    ys = np.arange(n)
    # Rows with the greatest colour variation eliminate blank bands first.
    contrast = np.ptp(target, axis=1).max(axis=1)
    for y in np.argsort(contrast)[::-1]:
        xs = np.flatnonzero(mask[y])
        if not len(xs):
            continue
        colors = target[y, xs]
        background = np.median(colors, axis=0)
        strength = np.abs(colors - background).max(axis=1)
        budget = int(0.005 * len(xs))
        if len(xs) <= budget:
            continue
        probes = xs[np.argsort(strength)[-(budget + 4) :]]
        hits = np.zeros(len(ys), dtype=np.int32)
        for x in probes:
            hits += np.abs(out[ys + y, left + x] - target[y, x]).max(axis=1) > 8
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
    for i, line in enumerate(lines):
        l, t, r, b = line["expectedBox"]
        band = expected[t:b, l:r]
        shown = mask[t:b, l:r]
        if not shown.any() or not np.ptp(band[shown], axis=0).any():
            excluded.add(i)
            continue
        candidates = locate(out, band, shown, l)
        if not candidates:
            # A damaged line can retain only part of its ink. Look for
            # surviving rows at the expected position, excluding flat rows.
            section = out[t:b, l:r]
            survives = section.shape == band.shape and any(
                np.ptp(row[m], axis=0).any() and agrees(a[None], row[None], m[None])
                for a, row, m in zip(section, band, shown)
                if m.any()
            )
            defects[i] = "mixed" if survives else "missing"
            continue
        found[i] = [(y, l) for y in sorted(candidates, key=lambda y: abs(y - t))]

    # A right-aligned "3" also matches the suffix of "13". A wider matching
    # line explains that ink, including when the wider line itself is doubled.
    extents = defaultdict(set)
    for i, matches in found.items():
        l, t, r, b = lines[i]["expectedBox"]
        for y, _ in matches:
            extents[y].add((l, r, b - t))
    for i, matches in found.items():
        l, t, r, b = lines[i]["expectedBox"]
        found[i] = [
            (y, l)
            for y, _ in matches
            if not any(
                left <= l
                and r <= right
                and right - left > r - l
                and row + height + 1 >= y + b - t
                for row in range(y - 1, y + 2)
                for left, right, height in extents.get(row, ())
            )
        ]

    # Repeated labels can have different candidate sets because the crops
    # expose different columns. Assign each occurrence once across sets.
    # Outward rounding of fractional DOM bounds can include one extra row
    # above the same ink. Those two origins denote one occurrence.
    canonical = {}
    for y, l in sorted(
        {p for candidates in found.values() for p in candidates},
        key=lambda p: (p[1], p[0]),
    ):
        previous = canonical.get((y - 1, l))
        canonical[y, l] = previous if previous == (y - 1, l) else (y, l)
    owner, selected = {}, {}
    for i in sorted(found, key=lambda i: len(found[i])):
        # Find an augmenting path, preferring the closest unused occurrence.
        queue = deque([i])
        prior = {i: None}
        while queue:
            current = queue.popleft()
            for match in found[current]:
                pos = canonical[match]
                other = owner.get(pos)
                if other is None:
                    while True:
                        owner[canonical[match]] = current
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
    for i, (y, l) in selected.items():
        line = lines[i]
        _, t, r, b = line["expectedBox"]
        positions[i] = (line["pageBox"][1] + y - t, line["pageBox"][0])
        shown = mask[t:b, l:r]
        yy, xx = np.nonzero(shown)
        # Ignore crop margins in the provenance test just as in truth matching.
        top, bottom = int(yy.min()), int(yy.max()) + 1
        left, right = int(xx.min()), int(xx.max()) + 1
        for shot in shots:
            sx = l + x0 * scale - shot["left"] * scale + left
            sy = t + y0 * scale - (shot["y"] + shot["top"]) * scale + top
            h, w = bottom - top, right - left
            if (
                sx < 0
                or sy < 0
                or sx + w > (shot["right"] - shot["left"]) * scale
                or sy + h > (shot["bottom"] - shot["top"]) * scale
            ):
                continue
            source = pixels(shot["file"])[sy : sy + h, sx : sx + w]
            if agrees(
                out[y + top : y + bottom, l + left : l + right],
                source,
                shown[top:bottom, left:right],
            ):
                break
        else:
            defects[i] = "mixed"
    for i, candidates in found.items():
        for match in candidates:
            pos = canonical[match]
            if pos not in owner:
                defects[i] = "doubled"
                owner[pos] = i
    return report(lines, positions, defects, excluded=excluded)
