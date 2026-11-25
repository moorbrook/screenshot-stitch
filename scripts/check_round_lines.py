# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Check pixel and image-line verdicts in a round of grade.ts JSON lines."""

import argparse
import json
from pathlib import Path

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("round", type=Path)
args = cli.parse_args()
checked = 0
failures = []
for row in args.round.read_text().splitlines():
    case = json.loads(row)
    if case["expect"] == "stitch" and case["verdict"] == "pass":
        checked += 1
        verdict = case["line_grade"]["verdict"]
        if verdict != "pass":
            failures.append(f"{case['case']}: pixel pass, line {verdict}")
if failures:
    raise SystemExit("\n".join(failures))
if not checked:
    raise SystemExit("Round contains no pixel-passing stitches")
print(f"All {checked} pixel-passing stitches passed the line check.")
