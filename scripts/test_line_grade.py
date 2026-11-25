# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow"]
# ///
"""Exercise the referee CLI with displaced line bands and two source shots."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


class LinePlants(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name)
        self.truth = Image.new("RGB", (160, 100), "white")
        draw = ImageDraw.Draw(self.truth)
        self.words = ["Alpha", "Bravo", "Charlie", "Delta"]
        lines = []
        for i, word in enumerate(self.words):
            y = i * 20 + 4
            draw.text((12, y), word, fill="black")
            box = [12, y, 60, y + 14]
            lines.append(
                {
                    "text": word,
                    "fixed": "header" if i == 0 else None,
                    "pageBox": box,
                    "expectedBox": box,
                }
            )
        self.truth.save(self.case / "truth.png")
        shots = []
        for i, y in enumerate([0, 20]):
            name = f"shot-{i}.png"
            self.truth.crop((0, y, 160, y + 80)).save(self.case / name)
            shots.append(
                {
                    "file": name,
                    "y": y,
                    "top": 0,
                    "bottom": 80,
                    "left": 0,
                    "right": 160,
                    "fixed": [{"kind": "header", "x": 0, "y": 0, "w": 160, "h": 20}]
                    if i == 0
                    else [],
                }
            )
        manifest = {"scale": 1, "shots": shots, "lines": lines, "blocks": []}
        (self.case / "manifest.json").write_text(json.dumps(manifest))

    def grade(self, image, words=None):
        image.save(self.case / "stitched.png")
        args = [
            sys.executable,
            str(Path(__file__).with_name("grade.py")),
            str(self.case),
            "stitch",
            "stitched",
            str(self.case / "stitched.png"),
        ]
        if words is not None:
            text = self.case / "merged.txt"
            text.write_text("\n".join(words))
            args += ["--text", str(text)]
        return json.loads(subprocess.check_output(args))

    def check_plant(self, image, defects, *, words=None):
        field = "line_grade" if words is None else "text_grade"
        actual = self.grade(image, words)[field]
        self.assertEqual(actual["verdict"], "WRONG")
        self.assertEqual([(d["text"], d["status"]) for d in actual["defects"]], defects)
        clean = self.grade(self.truth, self.words)[field]
        self.assertEqual((clean["verdict"], clean["counts"]["present"]), ("pass", 4))

    def rearrange(self, order):
        img = Image.new("RGB", (160, 20 * len(order)))
        for i, j in enumerate(order):
            img.paste(self.truth.crop((0, 20 * j, 160, 20 * j + 20)), (0, 20 * i))
        return img

    def test_missing(self):
        self.check_plant(self.rearrange([0, 2, 3, 4]), [("Bravo", "missing")])

    def test_doubled_header(self):
        self.check_plant(self.rearrange([0, 0, 1, 2, 3, 4]), [("Alpha", "doubled")])

    def test_out_of_order(self):
        self.check_plant(
            self.rearrange([0, 2, 1, 3, 4]),
            [("Bravo", "out_of_order"), ("Charlie", "out_of_order")],
        )

    def splice(self, clean_halves):
        # Each shot obscures a different part of Bravo. A stitch cuts between
        # them to use either both clean halves or both obscured halves.
        for i, y in [(0, 24), (1, 14)]:
            path = self.case / f"shot-{i}.png"
            with Image.open(path) as img:
                ImageDraw.Draw(img).rectangle((12, y, 59, y + 2), fill="red")
                img.save(path)
        spliced = self.truth.copy()
        with (
            Image.open(self.case / "shot-0.png") as upper,
            Image.open(self.case / "shot-1.png") as lower,
        ):
            top, bottom = (lower, upper) if clean_halves else (upper, lower)
            top_y, bottom_y = (4, 30) if clean_halves else (24, 10)
            spliced.paste(top.crop((12, top_y, 60, top_y + 6)), (12, 24))
            spliced.paste(bottom.crop((12, bottom_y, 60, bottom_y + 8)), (12, 30))
        return spliced

    def test_clean_seam(self):
        spliced = self.splice(clean_halves=True)
        self.assertEqual(spliced.tobytes(), self.truth.tobytes())
        self.assertEqual(self.grade(spliced)["line_grade"]["verdict"], "pass")

    def test_mixed(self):
        self.check_plant(self.splice(clean_halves=False), [("Bravo", "mixed")])

    def test_single_shot_obscures_line(self):
        self.splice(clean_halves=False)
        with Image.open(self.case / "shot-0.png") as upper:
            damaged = self.truth.copy()
            damaged.paste(upper.crop((12, 24, 60, 38)), (12, 24))
        self.check_plant(damaged, [("Bravo", "missing")])

    def test_matching_pixels_outside_a_line(self):
        # A matching mark already in the reference is not an extra occurrence.
        self.truth.paste(self.truth.crop((12, 24, 60, 38)), (12, 84))
        self.truth.save(self.case / "truth.png")
        self.assertEqual(self.grade(self.truth)["line_grade"]["defects"], [])
        changed = self.truth.copy()
        changed.paste(self.truth.crop((12, 24, 60, 38)), (12, 47))
        grade = self.grade(changed)["line_grade"]
        self.assertIn(("Bravo", "doubled"), [(d["text"], d["status"]) for d in grade["defects"]])

    def label_pair(self, prefix):
        # A longer label contains exactly the same pixels at the same x.
        self.truth.paste(self.truth.crop((12, 24, 60, 38)), (12, 44))
        ImageDraw.Draw(self.truth).text((2, 44), prefix, fill="black")
        self.truth.save(self.case / "truth.png")
        manifest = json.loads((self.case / "manifest.json").read_text())
        longer = manifest["lines"][2]
        longer.update(
            text=prefix + "Bravo", pageBox=[2, 44, 60, 58], expectedBox=[2, 44, 60, 58]
        )
        (self.case / "manifest.json").write_text(json.dumps(manifest))
        for i, y in enumerate([0, 20]):
            self.truth.crop((0, y, 160, y + 80)).save(self.case / f"shot-{i}.png")

    def test_matching_labels_with_different_padding(self):
        self.label_pair(" ")
        self.assertEqual(self.grade(self.truth)["line_grade"]["defects"], [])
        grade = self.grade(self.rearrange([0, 1, 2, 2, 3, 4]))["line_grade"]
        self.assertEqual(grade["counts"]["doubled"], 1)

    def test_suffix_is_not_a_second_line(self):
        self.label_pair("X")
        self.check_plant(self.rearrange([0, 1, 2, 2, 3, 4]), [("XBravo", "doubled")])
        self.assertEqual(self.grade(self.truth)["line_grade"]["defects"], [])
        self.check_plant(self.rearrange([0, 2, 3, 4]), [("Bravo", "missing")])

    def test_missing_occurrence_of_repeated_line(self):
        self.label_pair(" ")
        for index in (1, 2):
            with self.subTest(index=index):
                damaged = self.truth.copy()
                y = index * 20 + 4
                damaged.paste("white", (2, y, 60, y + 14))
                defects = self.grade(damaged)["line_grade"]["defects"]
                self.assertEqual([(d["line"], d["status"]) for d in defects], [(index, "missing")])

    def test_overlapping_expected_boxes(self):
        path = self.case / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["lines"].insert(2, {
            "text": "ravo", "fixed": None,
            "pageBox": [19, 24, 60, 38], "expectedBox": [19, 24, 60, 38],
        })
        path.write_text(json.dumps(manifest))
        grade = self.grade(self.truth)["line_grade"]
        self.assertEqual((grade["defects"], grade["counts"]["present"]), ([], 5))

    def test_text_missing(self):
        self.check_plant(
            self.truth, [("Bravo", "missing")], words=["Alpha", "Charlie", "Delta"]
        )


if __name__ == "__main__":
    unittest.main()
