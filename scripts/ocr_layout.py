"""Row and gutter rules shared in behavior with src/ocr.rs."""

from itertools import pairwise


def rows(boxes):
    def center(i):
        _, t, _, b = boxes[i]
        return t + (b - t) // 2

    def height(i):
        return boxes[i][3] - boxes[i][1]

    def row_position(i):
        left, top, _, bottom = boxes[i]
        return center(i), left, top, bottom

    def row_major(indices):
        by_y = sorted(indices, key=row_position)
        start = 0
        while start < len(by_y):
            first = by_y[start]
            cutoff = center(first) + height(first) // 3
            end = start + 1
            while end < len(by_y) and center(by_y[end]) <= cutoff:
                end += 1
            yield sorted(by_y[start:end], key=lambda i: boxes[i][:2])
            start = end

    def gutter(indices):
        edges = sorted(
            edge
            for i in indices
            for edge in ((boxes[i][0], False), (boxes[i][2], True))
        )
        left, right = 0, len(indices)
        best = None
        gap = None
        for (start, end_edge), (end, _) in pairwise(edges):
            if end_edge:
                left += 1
            else:
                right -= 1
            cross = len(indices) - left - right
            support = min(left, right)
            score = (-cross, end - start, support)
            if (
                end - start >= 24
                and support >= 2
                and cross < support
                and (best is None or score > best)
            ):
                best, gap = score, (start, end)
        return gap

    def aligned(left, right):
        i = j = matches = 0
        while i < len(left) and j < len(right):
            a, b = left[i], right[j]
            ca, cb = center(a), center(b)
            if abs(ca - cb) <= min(height(a), height(b)) // 3:
                matches += 1
                i += 1
                j += 1
            elif ca < cb:
                i += 1
            else:
                j += 1
        return matches * 2 > min(len(left), len(right))

    def visit(indices):
        gap = gutter(indices)
        if gap is not None:
            start, end = gap
            left = [i for i in indices if boxes[i][2] <= start]
            right = [i for i in indices if boxes[i][0] >= end]
            spans = [
                (min(boxes[i][1] for i in side), max(boxes[i][3] for i in side))
                for side in (left, right)
            ]
            (lt, lb), (rt, rb) = spans
            top, bottom = min(lt, rt), max(lb, rb)
            crossing = [i for i in indices if boxes[i][2] > start and boxes[i][0] < end]
            if (
                lt < rb
                and rt < lb
                and all(boxes[i][1] >= bottom or boxes[i][3] <= top for i in crossing)
            ):
                left.sort(key=row_position)
                right.sort(key=row_position)
                if not aligned(left, right):
                    yield from row_major(i for i in crossing if boxes[i][3] <= top)
                    yield from visit(left)
                    yield from visit(right)
                    yield from row_major(i for i in crossing if boxes[i][3] > top)
                    return
        yield from row_major(indices)

    return list(visit(range(len(boxes))))
