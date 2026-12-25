import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
        reports = self.reports(strip)
        self.assertEqual(len(reports), 2)
        for report, ends in zip(reports, [("008", "006"), ("003", "004")]):
            order = report["result"]["order"]
            self.assertEqual((order[0], order[-1]), ends)
            self.assertEqual(len(set(order)), 19)
            self.assertEqual(report["candidate_counts"], {"right": 18})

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
