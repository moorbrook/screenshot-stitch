# Experimental OCR models

The detector is a PP-OCRv6 tiny export at warm start. The recognizer
is a PP-OCRv6 tiny export fine-tuned for 1,000 updates on synthetic screen
renders. The detector uses a 0.30 bitmap threshold and a 1,600-pixel
long-side limit. The recognizer JSON records the training vocabulary.
The export places the CTC blank first and the space last.

Both models derive from PaddleOCR 3.7.0 checkpoints and retain its
Apache 2.0 license. The repository README records the local training and
export commands.
