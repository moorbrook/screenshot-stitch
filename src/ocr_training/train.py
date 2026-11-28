# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["paddlepaddle==3.3.1", "opencv-python-headless", "pyyaml", "numpy", "rapidfuzz", "einops", "shapely", "pyclipper", "requests", "tqdm", "packaging", "typing-extensions"]
# ///
"""Warm-start PP-OCRv6 tiny on captured pages and rendered screen glyphs."""

import argparse
import json
import math
import random
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import paddle
import yaml
from rapidfuzz.distance import Levenshtein

GLYPHS = "✓+-▾▸›‹…👍👎"
TEMPLATES = {"chat-transcript", "sticky-table", "review-diff", "long-form", "test-run"}
SCALE_PAGES = Path(__file__).with_name("scale-pages.txt")
WIDTH = 1024
HEIGHT = 48
DETECTOR_MAX_SIDE = 1600  # Same input cap as the checkpoint scorer.
DB_UNCLIP = 1.6  # RapidOCR's detector polygon expansion.


def emit(**fields):
    print(
        json.dumps(fields, ensure_ascii=False, default=lambda value: value.item()),
        flush=True,
    )


def pages(folders, templates=TEMPLATES):
    for folder in folders:
        for manifest in sorted(folder.glob("*/manifest.json")):
            if (
                folder.name == "train-captures"
                and manifest.parent.name.rsplit("-", 1)[0] not in templates
            ):
                continue
            m = json.loads(manifest.read_text())
            yield manifest.with_name("truth.png"), m


def lines(image, manifest):
    h, w = image.shape[:2]
    for line in manifest["lines"]:
        if line["fixed"]:
            continue
        l, t, r, b = line["pageBox"]
        label = " ".join(line["text"].split())
        if not label or not (0 <= l < r <= w and 0 <= t < b <= h):
            continue
        yield (l, t, r, b), label


def check_memory():
    info = Path("/proc/meminfo")
    if info.is_file():
        available = next(
            int(line.split()[1])
            for line in info.read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if available < 3 * 1024 * 1024:
            raise MemoryError("less than 3 GiB available on the training host")


def rec_examples(entries, seed, detected=None):
    items = []
    for path, manifest in entries:
        check_memory()
        prioritize = path.parent.name.startswith("diff-")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot read {path}")
        pool = list(lines(image, manifest))
        if detected:
            index = detected / path.parent.parent.name / (path.parent.name + ".json")
            boxes = json.loads(index.read_text())
            real = []
            for i, box in boxes.items():
                label = " ".join(manifest["lines"][int(i)]["text"].split())
                if label:
                    real.append((tuple(box), label))
            # Keep rendered labels even when the detector misses a small glyph.
            pool += real + real
        if len(pool) > 1100:
            marked, other = [], []
            for example in pool:
                group = marked if any(c in example[1] for c in GLYPHS) else other
                group.append(example)
            pool = marked + random.Random(seed).sample(other, min(len(other), 700))
        for ((l, t, r, b), label), copies in Counter(pool).items():
            w = max(2, min(WIDTH, math.ceil(HEIGHT * (r - l) / (b - t))))
            # CTC needs a blank position between identical consecutive symbols.
            positions = len(label) + sum(a == b for a, b in pairwise(label))
            if positions * 4 > w:
                continue
            chip = cv2.resize(
                image[t:b, l:r], (w, HEIGHT), interpolation=cv2.INTER_LINEAR
            )
            items.extend([(chip, label)] * (copies * (3 if prioritize else 1)))
    return items


def select(items, n, seed):
    rng = random.Random(seed)
    marked = [
        i for i, (_, label) in enumerate(items) if any(c in label for c in GLYPHS)
    ]
    subset = set(rng.sample(marked, min(len(marked), n // 2)))
    other = [i for i in range(len(items)) if i not in subset]
    subset.update(rng.sample(other, min(len(other), n - len(subset))))
    return [items[i] for i in sorted(subset)]


def rec_batches(items, size):
    ordered = sorted(items, key=lambda item: item[0].shape[1])
    for i in range(0, len(ordered), size):
        batch = ordered[i : i + size]
        width = max(32, math.ceil(batch[-1][0].shape[1] / 32) * 32)
        x = np.zeros((len(batch), 3, HEIGHT, width), dtype=np.float32)
        for j, (chip, _) in enumerate(batch):
            x[j, :, :, : chip.shape[1]] = chip.transpose(2, 0, 1) / 127.5 - 1
        yield x, [label for _, label in batch]


def checkpoint(args, kind, step, model):
    path = args.output.with_name(f"{args.output.name}-{step}.pdparams")
    paddle.save(model.state_dict(), str(path))
    if not args.r1d_validation:
        return None
    scripts = Path(__file__).resolve().parent
    onnx = path.with_suffix(".onnx")
    export = [
        "uv",
        "run",
        "--offline",
        str(scripts / "export.py"),
        kind,
        str(args.upstream),
        str(path),
        str(onnx),
    ]
    if kind == "rec":
        export += [
            "--size",
            args.size,
            "--stock",
            str(args.weights),
            "--vocabulary",
            str(args.output.with_suffix(".dict.json")),
        ]
    with path.with_suffix(".export.log").open("w") as log:
        subprocess.run(export, stdout=log, stderr=subprocess.STDOUT, check=True)
    detector = onnx if kind == "det" else args.validation_detector
    validate = [
        "uv",
        "run",
        "--offline",
        str(scripts / "validate.py"),
        str(args.r1d_validation),
        "--det",
        str(detector),
    ]
    if kind == "rec":
        validate += ["--rec", str(onnx)]
    score = json.loads(subprocess.check_output(validate, text=True))
    emit(kind=kind, step=step, validation=score)
    return score["exact"]


def model_config(upstream, kind, size="tiny"):
    sys.path.insert(0, str(upstream))
    with redirect_stdout(sys.stderr):
        from ppocr.modeling.architectures.base_model import BaseModel

    config = upstream / f"configs/{kind}/PP-OCRv6/PP-OCRv6_{size}_{kind}.yml"
    return BaseModel, yaml.safe_load(config.read_text())


def stock_symbols(upstream, config):
    dictionary = upstream / config["Global"]["character_dict_path"]
    return ["", *dictionary.read_text().splitlines(), " "]


def warm_start(model, source, skip=()):
    state = model.state_dict()
    retained = {}
    mismatched = []
    for k, value in state.items():
        if k.startswith(skip):
            continue
        if k in source and tuple(source[k].shape) == tuple(value.shape):
            retained[k] = paddle.to_tensor(source[k])
        else:
            mismatched.append(k)
    if mismatched:
        raise ValueError(f"unmatched warm-start weights: {mismatched[:16]}")
    state.update(retained)
    model.set_state_dict(state)
    return len(retained)


class ScreenRecognizer(paddle.nn.Layer):
    def __init__(self, base, symbols, stock, source):
        super().__init__()
        self.backbone = base.backbone
        self.encoder = base.head.ctc_encoder
        self.stock_head = base.head.ctc_head
        self.projection_name = "fc" if self.stock_head.mid_channels is None else "fc2"
        width = self.projection.weight.shape[0]
        setattr(
            self.stock_head, self.projection_name, paddle.nn.Linear(width, len(symbols))
        )
        key = f"head.ctc_head.{self.projection_name}"
        old_weights = np.asarray(source[key + ".weight"])
        old_bias = np.asarray(source[key + ".bias"])
        if len(stock) != old_weights.shape[1]:
            raise ValueError(
                f"stock dictionary {len(stock)} does not match head {old_weights.shape}"
            )
        dst_weight = self.projection.weight.numpy()
        dst_bias = self.projection.bias.numpy()
        known = {c: i for i, c in enumerate(stock)}
        for i, char in enumerate(symbols):
            if char in known:
                dst_weight[:, i] = old_weights[:, known[char]]
                dst_bias[i] = old_bias[known[char]]
        self.projection.weight.set_value(dst_weight)
        self.projection.bias.set_value(dst_bias)
        emit(
            glyph_head=len(symbols),
            transferred=sum(ch in known for ch in symbols),
            new_glyphs=[ch for ch in symbols if ch not in known],
        )

    @property
    def projection(self):
        return getattr(self.stock_head, self.projection_name)

    def forward(self, x):
        return self.stock_head(self.encoder(self.backbone(x)))


def rec_decode(values, symbols):
    picks = values.argmax(axis=-1)
    return [
        "".join(
            symbols[c] for j, c in enumerate(row) if c and (j == 0 or c != row[j - 1])
        )
        for row in picks
    ]


def rec_eval(model, items, symbols):
    model.eval()
    exact = chars = edits = 0
    classes = Counter()
    with paddle.no_grad():
        for x, labels in rec_batches(items, 16):
            predicted = rec_decode(model(paddle.to_tensor(x)).numpy(), symbols)
            for guess, truth in zip(predicted, labels, strict=True):
                guess = " ".join(guess.split())
                exact += guess == truth
                chars += len(truth)
                edits += Levenshtein.distance(guess, truth)
                for glyph in GLYPHS:
                    classes[glyph + "_expected"] += truth.count(glyph)
                    classes[glyph + "_miss"] += max(
                        0, truth.count(glyph) - guess.count(glyph)
                    )
    return {
        "lines": len(items),
        "exact": exact,
        "characters": chars,
        "edits": edits,
        "classes": dict(classes),
    }


def train_rec(args, train, seen, holdout):
    model_class, config = model_config(args.upstream, "rec", args.size)
    arch = config["Architecture"]
    source = paddle.load(str(args.weights))
    stock = stock_symbols(args.upstream, config)
    count = len(stock)
    arch["Head"]["out_channels_list"] = {
        "CTCLabelDecode": count,
        "NRTRLabelDecode": count + 3,
    }
    base = model_class(arch)
    kept = warm_start(base, source, ("head.gtc_head.", "head.before_gtc."))
    train_rows = rec_examples(train, args.seed, args.detected_crops)
    seen_rows = select(rec_examples(seen, args.seed + 1), 256, args.seed + 1)
    hold_rows = select(rec_examples(holdout, args.seed + 2), 256, args.seed + 2)
    matched_seen = select(
        rec_examples(list(pages([args.dataset / "font-seen"])), args.seed + 2),
        256,
        args.seed + 2,
    )
    alphabet = set("".join(label for _, label in train_rows)) | set(GLYPHS)
    if not args.observed_alphabet:
        alphabet.update(chr(code) for code in range(32, 127))
    symbols = ["", *sorted(alphabet)]
    letters = {c: i for i, c in enumerate(symbols)}
    model = ScreenRecognizer(base, symbols, stock, source)
    if args.resume:
        previous_symbols = json.loads(args.resume_dictionary.read_text())
        previous = paddle.load(str(args.resume))
        weights_key = f"stock_head.{model.projection_name}.weight"
        bias_key = f"stock_head.{model.projection_name}.bias"
        if previous_symbols != symbols:
            state = model.state_dict()
            w = state[weights_key].numpy()
            b = state[bias_key].numpy()
            old_w = previous[weights_key].numpy()
            old_b = previous[bias_key].numpy()
            old = {character: i for i, character in enumerate(previous_symbols)}
            for i, character in enumerate(symbols):
                if character in old:
                    w[:, i] = old_w[:, old[character]]
                    b[i] = old_b[old[character]]
            previous[weights_key] = paddle.to_tensor(w)
            previous[bias_key] = paddle.to_tensor(b)
        model.set_state_dict(previous)
    del source, base
    args.output.with_suffix(".dict.json").write_text(
        json.dumps(symbols, ensure_ascii=False)
    )
    emit(
        kind="rec",
        warm_start=kept,
        train=len(train_rows),
        seen=len(seen_rows),
        holdout=len(hold_rows),
    )
    rng = random.Random(args.seed)
    train_rows.sort(key=lambda row: row[0].shape[1])
    widths = [row[0].shape[1] for row in train_rows]
    optimizer = paddle.optimizer.Adam(
        learning_rate=args.lr, parameters=model.parameters()
    )
    checkpoints = set(range(0, args.steps + 1, args.evaluate)) | {args.steps}
    best = -1
    stalled = 0
    for step in range(args.steps + 1):
        if step in checkpoints:
            emit(
                kind="rec",
                step=step,
                seen=rec_eval(model, seen_rows, symbols),
                heldout_font=rec_eval(model, hold_rows, symbols),
                paired_seen=rec_eval(model, matched_seen, symbols),
            )
            score = checkpoint(args, "rec", step, model)
            if score is not None:
                stalled = 0 if score > best else stalled + 1
                best = max(best, score)
                if stalled == 3:
                    emit(kind="rec", stopped=step, best=best, patience=stalled)
                    break
        if step == args.steps:
            break
        # Keep pretrained normalization statistics and ask the CTC head for logits.
        model.eval()
        model.stock_head.training = True
        width_anchor = rng.choice(widths)
        lower = bisect_left(widths, width_anchor / 1.65)
        upper = bisect_right(widths, width_anchor * 1.65)
        batch = [train_rows[i] for i in rng.choices(range(lower, upper), k=args.batch)]
        x, text = next(rec_batches(batch, args.batch))
        labels = np.zeros((len(text), max(map(len, text))), dtype=np.int32)
        for i, value in enumerate(text):
            labels[i, : len(value)] = [letters[c] for c in value]
        logits = model(paddle.to_tensor(x)).transpose((1, 0, 2))
        loss = paddle.nn.functional.ctc_loss(
            logits,
            paddle.to_tensor(labels),
            paddle.full([len(text)], logits.shape[0], dtype="int64"),
            paddle.to_tensor([len(x) for x in text], dtype="int64"),
        )
        if not np.isfinite(loss.item()):
            raise ValueError(f"nonfinite CTC loss at step {step}")
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        if (step + 1) % 10 == 0:
            check_memory()
            emit(kind="rec", train_step=step + 1, loss=loss.item())


def label_windows(annotations, tile, width, height):
    owners = defaultdict(list)
    for box, _ in annotations:
        l, t, r, b = box
        owners[((t + b) // (2 * tile), (l + r) // (2 * tile))].append(box)
    margin = tile // 32
    for (row, col), owned in sorted(owners.items()):
        yield (
            max(0, min(col * tile, min(box[0] for box in owned) - margin)),
            max(0, min(row * tile, min(box[1] for box in owned) - margin)),
            min(width, max((col + 1) * tile, max(box[2] for box in owned) + margin)),
            min(height, max((row + 1) * tile, max(box[3] for box in owned) + margin)),
        )


def db_core_height(width, height):
    # For a rectangle of width w and center height c, DB grows its height
    # to c + unclip * w*c/(w+c). Solve for the center that gives label height.
    term = (1 + DB_UNCLIP) * width - height
    center = (math.sqrt(term * term + 4 * width * height) - term) / 2
    return max(1, round(center))


def det_tile(image, annotations, window):
    left, top, right, bottom = window
    width, height = right - left, bottom - top
    span = max(DETECTOR_MAX_SIDE, width, height)
    out_w = max(1, width * DETECTOR_MAX_SIDE // span)
    out_h = max(1, height * DETECTOR_MAX_SIDE // span)
    padded_w, padded_h = math.ceil(out_w / 32) * 32, math.ceil(out_h / 32) * 32
    crop = image[top:bottom, left:right]
    if span > DETECTOR_MAX_SIDE:
        crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    padded = cv2.copyMakeBorder(
        crop, 0, padded_h - out_h, 0, padded_w - out_w, cv2.BORDER_REPLICATE
    )
    mask = np.zeros((padded_h, padded_w), np.int8)
    mask[out_h:, :] = -1
    mask[:, out_w:] = -1
    labels = []
    for (l, t, r, b), text in annotations:
        a, c, d, e = max(l, left), max(t, top), min(r, right), min(b, bottom)
        if a >= d or c >= e:
            continue
        x0, y0 = (a - left) * out_w // width, (c - top) * out_h // height
        x1 = ((d - left) * out_w + width - 1) // width
        y1 = ((e - top) * out_h + height - 1) // height
        if (a, c, d, e) == (l, t, r, b):
            labels.append((x0, y0, x1, y1, text))
        else:
            mask[y0:y1, x0:x1] = -1
    # Keep complete annotations and supervise a full-width center band.
    for l, t, r, b, _ in labels:
        height = db_core_height(r - l, b - t)
        start = t + (b - t - height) // 2
        mask[start : start + height, l:r] = 1
    return padded, mask, labels


def det_tiles(entries, tile, sample=None):
    tiles = []
    for path, manifest in entries:
        check_memory()
        prioritize = path.parent.name.startswith("diff-")
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"cannot read {path}")
        h, w = img.shape[:2]
        annotations = list(lines(img, manifest))
        windows = list(label_windows(annotations, tile, w, h))
        if sample is not None and len(windows) > 40:
            windows = sample.sample(windows, 40)
        page_tiles = [det_tile(img, annotations, window) for window in windows]
        tiles.extend(page_tiles * (3 if prioritize else 1))
    return tiles


def det_inputs(batch):
    height = max(image.shape[0] for image, _, _ in batch)
    width = max(image.shape[1] for image, _, _ in batch)
    x = np.zeros((len(batch), 3, height, width), np.float32)
    targets = np.full((len(batch), height, width), -1, np.int8)
    for i, (image, mask, _) in enumerate(batch):
        h, w = mask.shape
        pixels = image.transpose(2, 0, 1).astype(np.float32)
        x[i, :, :h, :w] = (pixels / 255.0 - 0.5) / 0.5
        targets[i, :h, :w] = mask
    return paddle.to_tensor(x), targets


def det_eval(model, batch):
    model.eval()
    x, targets = det_inputs(batch)
    with paddle.no_grad():
        prob = model(x)["maps"].numpy()[:, 0]
    found = total = tp = predicted = positive = 0
    classes = Counter()
    for heat, mask, (_, _, boxes) in zip(prob, targets, batch, strict=True):
        ink = heat >= 0.3
        tp += np.count_nonzero(ink & (mask == 1))
        predicted += np.count_nonzero(ink & (mask >= 0))
        positive += np.count_nonzero(mask == 1)
        for l, t, r, b, text in boxes:
            total += 1
            hit = np.count_nonzero(ink[t:b, l:r]) >= max(2, (b - t) * (r - l) * 0.1)
            found += int(hit)
            if text[0] in GLYPHS:
                classes[text[0] + "_expected"] += 1
                classes[text[0] + "_miss"] += 1 - int(hit)
    return {
        "regions": total,
        "activated": found,
        "pixel_tp": tp,
        "pixel_predicted": predicted,
        "pixel_labeled": positive,
        "classes": dict(classes),
    }


def train_det(args, train, seen, holdout):
    model_class, config = model_config(args.upstream, "det")
    model = model_class(config["Architecture"])
    transferred = warm_start(model, paddle.load(str(args.weights)))
    tile_sample = random.Random(args.seed) if args.r1d_validation else None
    training = det_tiles(train, args.tile, tile_sample)
    batches = defaultdict(list)
    for example in training:
        batches[(example[0].shape[1] - 1) // 256].append(example)
    validation = det_tiles(seen, args.tile)
    fonts = det_tiles(holdout, args.tile)
    rng = random.Random(args.seed)
    validation = rng.sample(validation, min(len(validation), 12))
    fonts = rng.sample(fonts, min(len(fonts), 12))
    emit(kind="det", warm_start=transferred, train_tiles=len(training))
    optimizer = paddle.optimizer.Adam(
        learning_rate=args.lr, parameters=model.parameters()
    )
    checkpoints = set(range(0, args.steps + 1, args.evaluate)) | {args.steps}
    best = -1
    stalled = 0
    for step in range(args.steps + 1):
        if step in checkpoints:
            emit(
                kind="det",
                step=step,
                seen=det_eval(model, validation),
                heldout_font=det_eval(model, fonts),
            )
            score = checkpoint(args, "det", step, model)
            if score is not None:
                stalled = 0 if score > best else stalled + 1
                best = max(best, score)
                if stalled == 3:
                    emit(kind="det", stopped=step, best=best, patience=stalled)
                    break
        if step == args.steps:
            break
        # Keep pretrained BN statistics and train the deployed shrink-map path.
        model.eval()
        anchor = rng.choice(training)
        batch = rng.choices(batches[(anchor[0].shape[1] - 1) // 256], k=args.batch)
        x, targets = det_inputs(batch)
        prob = model(x)["maps"][:, 0]
        mask = paddle.to_tensor(targets, dtype="float32")
        valid = (mask >= 0).astype("float32")
        positive = (mask == 1).astype("float32")
        intersection = paddle.sum(prob * positive)
        dice = 1 - (2 * intersection + 1) / (
            paddle.sum(prob * valid) + paddle.sum(positive) + 1
        )
        bce = paddle.nn.functional.binary_cross_entropy(
            prob, positive, reduction="none"
        )
        loss = dice + paddle.sum(bce * valid) / paddle.sum(valid)
        if not np.isfinite(loss.item()):
            raise ValueError(f"nonfinite detector loss at step {step}")
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        if (step + 1) % 10 == 0:
            check_memory()
            emit(kind="det", train_step=step + 1, loss=loss.item())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("rec", "det"))
    ap.add_argument("upstream", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--observed-alphabet", action="store_true")
    ap.add_argument("--size", choices=("tiny", "small"), default="tiny")
    ap.add_argument("--serif-augmentation", action="store_true")
    ap.add_argument("--detected-crops", type=Path)
    ap.add_argument("--r1d-validation", type=Path)
    ap.add_argument("--validation-detector", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--resume-dictionary", type=Path)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--evaluate", type=int, default=30)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.kind == "det" and args.size != "tiny":
        ap.error("only the recognizer supports --size small")
    if args.kind == "rec" and args.r1d_validation and not args.validation_detector:
        ap.error("--validation-detector is required for scaled recognizer training")
    paddle.set_device("cpu")
    paddle.seed(args.seed)
    cv2.setNumThreads(1)
    train, seen = [], []
    templates = TEMPLATES
    if args.r1d_validation:
        templates = {line.split()[0] for line in SCALE_PAGES.read_text().splitlines()}
        case_counts = Counter(
            path.parent.name.rsplit("-", 1)[0]
            for path in (args.dataset / "train-captures").glob("*/manifest.json")
        )
        if set(case_counts) != templates or min(case_counts.values()) < 40:
            ap.error("scaled data needs at least 40 captures of each allowed page")
    for entry in pages(
        [args.dataset / "train-captures", args.dataset / "synthetic"], templates
    ):
        _, m = entry
        if not args.serif_augmentation and m["page"].endswith("serif-train.html"):
            continue
        (seen if m["seed"] in (14, 1279, 1280) else train).append(entry)
    holdout = list(pages([args.dataset / "font-eval"]))
    if not (train and seen and holdout):
        ap.error("missing training, evaluation, or held-out font renders")
    if any("holdout.html" in m["page"] for _, m in train):
        raise ValueError("held-out font in training data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    emit(
        train_pages=len(train),
        seen_pages=len(seen),
        font_eval_pages=len(holdout),
        holdout_font="Liberation Serif",
        scales=sorted({m["scale"] for _, m in train}),
    )
    (train_rec if args.kind == "rec" else train_det)(args, train, seen, holdout)


if __name__ == "__main__":
    main()
