# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow", "rapidfuzz"]
# ///
"""Exercise the referee CLI with displaced line bands and two source shots."""

import json
import subprocess
import sys
import unittest
from collections import Counter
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

    def grade(self, image, words=None, *, observed=None, cells=None, with_sidecar=True):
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
            if observed is None:
                manifest = json.loads((self.case / "manifest.json").read_text())
                boxes = {}
                for line in manifest["lines"]:
                    boxes.setdefault(line["text"], []).append(line["expectedBox"])
                seen = Counter()
                observed = []
                for word in words:
                    choices = boxes.get(word, [[150, 85, 155, 90]])
                    observed.append(choices[seen[word] % len(choices)])
                    seen[word] += 1
            sidecar = [
                dict(zip(("left", "top", "right", "bottom"), box, strict=True), text=word)
                for word, box in zip(words, observed, strict=True)
            ]
            if cells is not None:
                for row, pieces in zip(sidecar, cells, strict=True):
                    row["cells"] = [
                        dict(zip(("left", "top", "right", "bottom"), box, strict=True), text=word)
                        for word, box in pieces
                    ]
            if with_sidecar:
                self.case.joinpath("merged.txt.boxes.json").write_text(json.dumps(sidecar))
            args += ["--text", str(text)]
        return json.loads(subprocess.check_output(args))

    def check_plant(self, image, defects, *, words=None):
        field = "line_grade" if words is None else "cell_grade"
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

    def set_lines(self, entries):
        path = self.case / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["lines"] = [
            {"text": text, "fixed": None, "pageBox": box, "expectedBox": box}
            for text, box in entries
        ]
        path.write_text(json.dumps(manifest))

    def test_text_edits_with_repeated_lines(self):
        expected = ["Alpha", "▾", "Bravo", "Charlie", "▾", "Delta"]
        boxes = [[12, y, 60, y + 10] for y in range(4, 82, 13)]
        self.set_lines(zip(expected, boxes, strict=True))
        cases = [
            (expected, "pass", [], []),
            (["Alpha", "Bravo", "Charlie", "▾", "Delta"], "WRONG", ["missing"], []),
            (["Alpha", "▾", "Bravo", "New", "Charlie", "▾", "Delta"], "WRONG", [], ["New"]),
            (["Alpha", "▾", "Charlie", "Bravo", "▾", "Delta"], "WRONG",
             ["out_of_order", "out_of_order"], []),
            (["Alpha", "▾", "Bravo", "Bravo", "Charlie", "▾", "Delta"], "WRONG", ["doubled"], []),
        ]
        for words, verdict, statuses, unexpected in cases:
            with self.subTest(words=words):
                observed = boxes[:1] + boxes[2:] if len(words) == 5 else None
                grade = self.grade(self.truth, words, observed=observed)["cell_grade"]
                self.assertEqual(grade["verdict"], verdict)
                self.assertEqual([d["status"] for d in grade["defects"]], statuses)
                self.assertEqual(grade.get("unexpected", []), unexpected)

    def test_text_misread_repeated_token_keeps_its_position(self):
        expected = ["Repeat", "Seven", "Eight", "Repeat", "Nine"]
        boxes = [[12, y, 60, y + 10] for y in range(4, 69, 13)]
        self.set_lines(zip(expected, boxes, strict=True))
        grade = self.grade(
            self.truth, ["Repeat", "Seven", "Eight", "Seven", "Nine"], observed=boxes
        )["cell_grade"]
        self.assertEqual(grade["counts"], {
            "present": 4, "missing": 1, "doubled": 0, "out_of_order": 0, "mixed": 0,
        })
        self.assertEqual(grade["defects"], [{"line": 3, "text": "Repeat", "status": "missing"}])
        self.assertEqual(grade["unexpected"], ["Seven"])
        clean = self.grade(self.truth, expected, observed=boxes)["cell_grade"]
        self.assertEqual((clean["verdict"], clean["counts"]["present"]), ("pass", 5))

    def test_wrong_size_still_gets_an_image_verdict_with_text(self):
        grade = self.grade(
            self.rearrange([0, 0, 1, 2, 3, 4]),
            ["Alpha", "Alpha", "Bravo", "Charlie", "Delta"],
            observed=[[12, y, 60, y + 14] for y in (4, 24, 44, 64, 104)],
        )
        self.assertEqual(grade["verdict"], "WRONG")
        self.assertEqual(grade["line_grade"]["counts"]["doubled"], 1)
        self.assertEqual(grade["cell_grade"], {"verdict": "unavailable", "why": "size"})

    def test_missing_sidecar_preserves_image_grade(self):
        grade = self.grade(self.truth, self.words, with_sidecar=False)
        self.assertEqual(grade["verdict"], "pass")
        self.assertEqual(grade["line_grade"]["counts"]["present"], 4)
        for key in ("text_grade", "cell_grade"):
            self.assertEqual(grade[key], {"verdict": "unavailable", "why": "no sidecar"})

    def crop_lower_shot(self):
        path = self.case / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["shots"][1]["right"] = 100
        path.write_text(json.dumps(manifest))
        self.truth.crop((0, 20, 100, 100)).save(self.case / "shot-1.png")

    def test_text_crop_uses_supplying_shot(self):
        self.set_lines([
            ("Full", [12, 24, 60, 38]),
            ("Clipped", [90, 44, 120, 58]),
            ("Hidden", [120, 64, 150, 78]),
        ])
        self.crop_lower_shot()
        grade = self.grade(self.truth, ["Full"])["cell_grade"]
        self.assertEqual(grade["verdict"], "pass")
        self.assertEqual(grade["counts"]["missing"], 0)
        self.assertEqual(grade["partial"], [{"line": 1, "text": "Clipped"}])
        self.assertEqual(grade["unjudged"], [2])
        grade = self.grade(self.truth, [])["cell_grade"]
        self.assertEqual(grade["defects"], [{"line": 0, "text": "Full", "status": "missing"}])

    def test_text_partial_line_is_optional_once(self):
        self.set_lines([
            ("Repeat", [12, 24, 60, 38]),
            ("Clipped", [90, 44, 120, 58]),
            ("Repeat", [90, 64, 120, 78]),
        ])
        self.crop_lower_shot()
        words = ["Repeat", "Clipped", "Repeat"]
        grade = self.grade(self.truth, words)["cell_grade"]
        self.assertEqual(grade["verdict"], "pass")
        self.assertEqual(grade["counts"]["present"], 1)
        self.assertNotIn("unexpected", grade)
        grade = self.grade(self.truth, words + ["Clipped", "Repeat"])["cell_grade"]
        self.assertEqual(grade["verdict"], "WRONG")
        self.assertEqual(grade["counts"]["doubled"], 1)
        self.assertEqual(grade["unexpected"], ["Clipped"])

    def test_text_reads_overlapping_table_cells_left_to_right(self):
        self.set_lines([
            ("Value one", [90, 24, 130, 38]),
            ("Label one", [12, 27, 60, 36]),
            ("Value two", [90, 44, 130, 58]),
            ("Label two", [12, 47, 60, 56]),
        ])
        grade = self.grade(self.truth, ["Label one", "Value one", "Label two", "Value two"])["cell_grade"]
        self.assertEqual((grade["verdict"], grade["counts"]["present"]), ("pass", 4))

    def test_text_reads_independent_columns_top_to_bottom(self):
        self.set_lines([
            ("Heading", [12, 4, 142, 18]),
            ("Right one", [105, 24, 145, 38]),
            ("Left one", [12, 25, 60, 39]),
            ("Left two", [12, 42, 60, 54]),
            ("Right two", [105, 56, 145, 70]),
            ("Left three", [12, 68, 60, 80]),
        ])
        words = ["Heading", "Left one", "Left two", "Left three", "Right one", "Right two"]
        grade = self.grade(self.truth, words)["cell_grade"]
        self.assertEqual((grade["verdict"], grade["counts"]["present"]), ("pass", 6))

    def test_whole_row_and_cell_grades(self):
        cells = [
            [("Label", [12, 24, 55, 38]), ("Value", [91, 24, 137, 38])],
            [("Next", [12, 44, 55, 58]), ("Entry", [91, 44, 137, 58])],
        ]
        self.set_lines([item for pair in cells for item in reversed(pair)])
        grade = self.grade(
            self.truth, ["Label Value", "Next Entry"],
            observed=[[12, 24, 137, 38], [12, 44, 137, 58]], cells=cells,
        )
        for key, count in (("text_grade", 2), ("cell_grade", 4)):
            self.assertEqual((grade[key]["verdict"], grade[key]["counts"]["present"]), ("pass", count))
            self.assertEqual(grade[key]["edits"], 0)
        split = self.grade(self.truth, ["Label", "Value", "Next", "Entry"])
        self.assertEqual(split["text_grade"]["counts"]["missing"], 2, "boxes split across output lines do not print a row")

    def test_whole_row_drop_double_and_swap_plants(self):
        cells = [
            ("Label", [12, 24, 55, 38]), ("Value", [91, 24, 137, 38]),
            ("Next", [12, 44, 55, 58]), ("Entry", [91, 44, 137, 58]),
        ]
        self.set_lines(cells)
        words = ["Label Value", "Next Entry"]
        bounds = [[12, 24, 137, 38], [12, 44, 137, 58]]
        for name, indices, defect, count in (
            ("drop a row", [0], "missing", 1),
            ("double a row", [0, 0, 1], "doubled", 1),
            ("swap two rows", [1, 0], "out_of_order", 2),
        ):
            with self.subTest(plant=name):
                grade = self.grade(self.truth, [words[i] for i in indices], observed=[bounds[i] for i in indices])["text_grade"]
                self.assertEqual((grade["verdict"], grade["counts"][defect]), ("WRONG", count), name)

    def test_whole_row_gutter_plant(self):
        cells = [
            ("Left one", [6, 24, 46, 32]), ("Left two", [6, 44, 46, 52]),
            ("Left three", [6, 64, 46, 72]), ("Right one", [110, 24, 150, 32]),
            ("Right two", [110, 54, 150, 62]), ("Right three", [110, 83, 150, 91]),
        ]
        self.set_lines(cells)
        words, bounds = zip(*cells, strict=True)
        clean = self.grade(self.truth, words, observed=bounds)["text_grade"]
        self.assertEqual(
            (clean["verdict"], clean["counts"]["present"]), ("pass", 6),
            "join two columns into one row: the grader must expect separate column rows",
        )
        grade = self.grade(
            self.truth, ["Left one Right one", *words[1:3], *words[4:]],
            observed=[[6, 24, 150, 32], *bounds[1:3], *bounds[4:]],
        )["text_grade"]
        self.assertEqual((grade["verdict"], grade["counts"]["missing"], grade.get("unexpected", [])),
                         ("WRONG", 2, ["Left one Right one"]), "join two columns into one row")

    def test_tied_centers_use_the_leftmost_row_anchor(self):
        from ocr_layout import rows

        boxes = [(80, 16, 104, 25), (6, 5, 46, 35), (60, 23, 74, 27)]
        self.assertEqual(
            rows(boxes), [[1, 2, 0]],
            "equal centers must choose the leftmost box as the row anchor",
        )


if __name__ == "__main__":
    unittest.main()
