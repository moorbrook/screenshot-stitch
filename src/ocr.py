# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["rapidocr==3.10.0", "onnxruntime==1.32.0"]
# ///
"""Read line boxes from a stitched PNG with local PP-OCRv6 models."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import cv2
from rapidocr import RapidOCR

MODEL_DIGESTS = {
    "ppocr-v6-tiny-det.onnx": "4ec366df96c0eb776dd81e2d430236231fd3e8da5c9d3c0bf17065fdb48340bc",
    "ppocr-v6-tiny-rec.onnx": "093f9395c3cb80e93fd9294e65c66cde065e9e381d26333a6857afc00ad6ae58",
    "ppocr-v6-tiny-rec.json": "a9b7b0a71b3943e5149d5c6953b073e321b9f0fb233621a998cd7cb9a711a376",
}


def engine(models):
    for name, digest in MODEL_DIGESTS.items():
        if sha256((models / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"OCR model SHA-256 mismatch: {name}")
    symbols = json.loads((models / "ppocr-v6-tiny-rec.json").read_bytes())
    cv2.setNumThreads(1)
    ocr = RapidOCR(
        params={
            "Global.use_cls": False,
            "Global.max_side_len": 4096,
            "Global.log_level": "warning",
            "Det.model_path": str(models / "ppocr-v6-tiny-det.onnx"),
            "Det.limit_type": "max",
            "Det.limit_side_len": 1600,
            "Det.thresh": 0.30,
            "Rec.model_path": str(models / "ppocr-v6-tiny-rec.onnx"),
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )
    recognizer = ocr._load_rec_model()
    if recognizer.session.get_character_list() != [
        c for c in symbols if c not in ("", " ")
    ]:
        raise ValueError(
            "OCR recognizer vocabulary differs from the verified dictionary"
        )
    return ocr


def recognize(ocr, image):
    height, width = image.shape[:2]
    step = 1024 if width > 1550 else 768
    margin = 80
    for start in range(0, height, step):
        lo = max(0, start - margin)
        end = min(height, start + step)
        result = ocr(image[lo : end + margin], use_cls=False)
        if result.txts is None:
            continue
        for box, text, confidence in zip(
            result.boxes, result.txts, result.scores, strict=True
        ):
            left, top = box.min(axis=0)
            right, bottom = box.max(axis=0)
            if start <= (top + bottom) / 2 + lo < end and text.strip():
                yield {
                    "left": max(0, int(left)),
                    "top": max(0, int(top) + lo),
                    "right": min(width, int(right) + 1),
                    "bottom": min(height, int(bottom) + lo + 1),
                    "text": text.strip(),
                    "confidence": float(confidence),
                }


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        # Run both models to verify the installation before going offline.
        import numpy as np

        ocr = engine(Path(__file__).resolve().parents[1] / "models")
        ocr(np.full((48, 96, 3), 255, dtype=np.uint8), use_cls=False)
        ocr(np.full((48, 96, 3), 255, dtype=np.uint8), use_det=False, use_cls=False)
    else:
        ocr = engine(Path(sys.argv[2]))
        image = cv2.imread(sys.argv[1])
        if image is None:
            raise ValueError("cannot read stitched PNG for OCR")
        json.dump(list(recognize(ocr, image)), sys.stdout, ensure_ascii=True)
