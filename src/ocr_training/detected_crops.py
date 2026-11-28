# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["rapidocr==3.10.0", "onnxruntime==1.32.0"]
# ///
"""Label actual detector crops by the captured DOM box on the same page."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from rapidocr import RapidOCR


def open_detector(model):
    global engine
    cv2.setNumThreads(1)
    engine = RapidOCR(
        params={
            "Global.use_cls": False,
            "Global.max_side_len": 4096,
            "Global.log_level": "warning",
            "Det.model_path": str(model.resolve(strict=True)),
            "Det.limit_type": "max",
            "Det.limit_side_len": 1600,
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def predicted(image):
    h, w = image.shape[:2]
    step = 1024 if w > 1550 else 768
    for start in range(0, h, step):
        lo = max(0, start - 80)
        end = min(h, start + step)
        out = engine(image[lo : end + 80], use_cls=False, use_rec=False)
        if out.boxes is None:
            continue
        for box in out.boxes:
            left, top = box.min(axis=0)
            right, bottom = box.max(axis=0)
            if start <= (top + bottom) / 2 + lo < end:
                l, t, r, b = (
                    max(0, int(left)),
                    max(0, int(top) + lo),
                    min(w, int(right) + 1),
                    min(h, int(bottom) + lo + 1),
                )
                if l < r and t < b:
                    yield l, t, r, b


def pair_predictions(image, m):
    h, w = image.shape[:2]
    buckets = defaultdict(list)
    truth = []
    for i, item in enumerate(m["lines"]):
        l, t, r, b = item["pageBox"]
        if (
            item["fixed"]
            or not item["text"].strip()
            or not (0 <= l < r <= w and 0 <= t < b <= h)
        ):
            continue
        idx = len(truth)
        truth.append((i, (l, t, r, b)))
        for band in range(t // 32, (b - 1) // 32 + 1):
            buckets[band].append(idx)
    matches = {}
    for l, t, r, b in predicted(image):
        candidates = set()
        for band in range(t // 32, (b - 1) // 32 + 1):
            candidates.update(buckets[band])
        reliable = []
        for idx in candidates:
            i, (a, c, d, e) = truth[idx]
            dx = min(r, d) - max(l, a)
            dy = min(b, e) - max(t, c)
            if 10 * dx >= 9 * (d - a) and 4 * dy >= 3 * (e - c):
                intersection = dx * dy
                union = (r - l) * (b - t) + (d - a) * (e - c) - intersection
                if intersection / union >= 0.25:
                    reliable.append((i, intersection / union))
        if len(reliable) == 1:
            i, score = reliable[0]
            if i not in matches or score > matches[i][0]:
                matches[i] = (score, [l, t, r, b])
    return {i: pair[1] for i, pair in matches.items()}


def crop_index(job):
    path, output = job
    data = json.loads(path.read_text())
    image = cv2.imread(str(path.with_name("truth.png")))
    if image is None:
        raise ValueError(f"could not read {path}")
    matches = pair_predictions(image, data)
    output.write_text(json.dumps(matches))
    return len(matches)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("detector", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--training-only", action="store_true")
    args = cli.parse_args()
    splits = ["train-captures", "synthetic"]
    if not args.training_only:
        splits += ["font-seen", "font-eval"]
    with ProcessPoolExecutor(
        args.jobs, initializer=open_detector, initargs=(args.detector,)
    ) as pool:
        for split in splits:
            dest = args.output / split
            dest.mkdir(parents=True, exist_ok=True)
            jobs = [
                (path, dest / (path.parent.name + ".json"))
                for path in sorted((args.dataset / split).glob("*/manifest.json"))
            ]
            total = sum(pool.map(crop_index, jobs))
            print(json.dumps({"split": split, "matched_crops": total}), flush=True)


if __name__ == "__main__":
    main()
