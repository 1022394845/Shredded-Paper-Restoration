import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from shredrestore.runner import run
from work.task1_strip import main as strip
from work.task2_grid import main as grid
from work.task3_duplex import main as duplex


class AttachmentTests(unittest.TestCase):
    def reports(self, module):
        with TemporaryDirectory() as tmp:
            run(Path(module.__file__), module.solve, ["--output-dir", tmp])
            return [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(Path(tmp).glob("*.json"))
            ]

    def test_strip(self):
        root = Path(__file__).resolve().parents[1]
        expected = {1: ("008", "006", 1763, 222), 2: ("003", "004", 1558, 186)}
        with TemporaryDirectory() as tmp:
            strip.main(["--output-dir", tmp])
            for number, (first, last, cost, gap) in expected.items():
                name = f"attachment{number}"
                report = json.loads((Path(tmp) / f"{name}.json").read_text("utf-8"))
                result = report["result"]
                order = result["order"]
                self.assertEqual((order[0], order[-1]), (first, last))
                self.assertEqual((result["cost"], result["gap"]), (cost, gap))
                self.assertEqual(result["manual_interventions"], [])
                self.assertEqual(report["candidate_counts"], {"right": 18})
                self.assertTrue(result["matches_mutual_chain"])
                self.assertEqual(sorted(order), [f"{i:03d}" for i in range(19)])
                files = report["artifacts"]
                self.assertTrue(files["pixel_verified"])
                with Image.open(Path(tmp) / files["page"]) as page:
                    self.assertEqual(page.size, (1368, 1980))
                    for pos, key in enumerate(order):
                        with Image.open(root / "data" / name / f"{key}.bmp") as source:
                            np.testing.assert_array_equal(
                                np.asarray(page)[:, pos * 72:(pos + 1) * 72],
                                np.asarray(source.convert("L")),
                            )
                with Image.open(Path(tmp) / files["annotated"]) as image:
                    self.assertGreater(image.height, 1980)
                with (Path(tmp) / files["order_csv"]).open(encoding="utf-8-sig") as f:
                    rows = list(csv.reader(f))[1:]
                    self.assertEqual([r[1] for r in rows], [k + ".bmp" for k in order])

    def test_grid(self):
        reports = self.reports(grid)
        self.assertEqual([r["candidate_counts"] for r in reports], [
            {"right": 154, "down": 71}, {"right": 130, "down": 44}
        ])

    def test_duplex(self):
        report, = self.reports(duplex)
        self.assertEqual(report["images"], 418)
        self.assertEqual(report["candidate_counts"], {"right": 231, "down": 132})
        supported = report["result"]["supported"]
        self.assertEqual(len(supported["right"]), 136)
        self.assertEqual(len(supported["down"]), 68)
