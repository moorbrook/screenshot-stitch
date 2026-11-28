# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["rapidocr==3.10.0", "onnxruntime==1.32.0", "pillow"]
# ///
"""Score exact OCR lines on fixed samples of the four r1d validation templates."""

import argparse
import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import rapidocr
from rapidocr import RapidOCR

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from line_grade import line_position

VALIDATION = ("sticky-table", "review-diff", "progress-article", "refuse-chat-branches")


def intersects(line, blocker):
    l, t, r, b = line
    x, y, w, h = (blocker[key] for key in ("x", "y", "w", "h"))
    return max(l, x) < min(r, x + w) and max(t, y) < min(b, y + h)


def visible_lines(manifest, shot, image):
    scale = manifest["scale"]
    x = shot["left"] * scale
    page_y = shot["y"] * scale
    y = shot["top"] * scale
    h, w = image.shape[:2]
    for line in manifest["lines"]:
        text = " ".join(line["text"].split())
        if line["fixed"] or not text:
            continue
        l, t, r, b = line["pageBox"]
        local = (l - x, t - page_y - y, r - x, b - page_y - y)
        if not (0 <= local[0] < local[2] <= w and 0 <= local[1] < local[3] <= h):
            continue
        viewport = (l / scale, (t - page_y) / scale, r / scale, (b - page_y) / scale)
        if any(intersects(viewport, blocker) for blocker in shot["fixed"]):
            continue
        yield local, text


def score(image, manifest, shot, recognize, engine):
    truth = list(visible_lines(manifest, shot, image))
    bands = defaultdict(list)
    observed = {}
    for index, (box, _) in enumerate(truth):
        for y in range(box[1] // 32, (box[3] - 1) // 32 + 1):
            bands[y].append((index, box))
    for line in recognize(engine, image):
        box = tuple(line[key] for key in ("left", "top", "right", "bottom"))
        candidates = set()
        for y in range(box[1] // 32, (box[3] - 1) // 32 + 1):
            candidates.update(bands[y])
        index = line_position(box, candidates)
        if index is not None:
            observed.setdefault(index, []).append(" ".join(line["text"].split()))
    return {
        "exact": sum(observed.get(i) == [text] for i, (_, text) in enumerate(truth)),
        "lines": len(truth),
        "no_box": len(truth) - len(observed),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("r1d", type=Path)
    cli.add_argument("--det", type=Path, required=True)
    cli.add_argument("--rec", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    bundled = Path(rapidocr.__file__).parent / "models"
    recognizer = args.rec or bundled / "PP-OCRv6_rec_small.onnx"
    engine = RapidOCR(
        params={
            "Global.use_cls": False,
            "Global.max_side_len": 4096,
            "Global.log_level": "warning",
            "Det.model_path": str(args.det.resolve(strict=True)),
            "Det.limit_type": "max",
            # Score at the same resolution as the timed candidate and crop builder.
            "Det.limit_side_len": 1600,
            "Rec.model_path": str(recognizer.resolve(strict=True)),
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )
    recognize = runpy.run_path(str(ROOT / "src/ocr.py"))["recognize"]
    templates = {}
    for template in VALIDATION:
        counts = Counter()
        for seed in (1, 2):
            folder = args.r1d / f"{template}-{seed}"
            manifests = sorted(folder.glob("*manifest.json"))
            if not manifests:
                raise ValueError(f"no manifests in {folder}")
            for path in manifests:
                manifest = json.loads(path.read_text())
                shots = manifest["shots"]
                for shot in (shots[0], shots[len(shots) // 2]):
                    shot_path = folder / shot["file"]
                    image = cv2.imread(str(shot_path))
                    if image is None:
                        raise ValueError(f"cannot read {shot_path}")
                    counts.update(score(image, manifest, shot, recognize, engine))
        if not counts["lines"]:
            raise ValueError(f"no visible validation lines in {template}")
        templates[template] = dict(counts)
    total = sum((Counter(counts) for counts in templates.values()), Counter())
    print(json.dumps({"templates": templates, **total}, sort_keys=True))


if __name__ == "__main__":
    main()
