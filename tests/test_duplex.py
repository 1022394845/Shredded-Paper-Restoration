import csv
import json
import unittest
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from shredrestore.optimization.duplex import horizontal_paths, oriented_path, refine
from work.task3_duplex.main import main
from work.task3_duplex.solver import flip_evidence, other_side


class DuplexTests(unittest.TestCase):
    def test_oriented_path_against_enumeration(self):
        rng = np.random.default_rng(42)
        n = 4
        cost = rng.integers(0, 60, (2 * n, 2 * n))
        rev = np.arange(2 * n) ^ 1
        cost += cost[np.ix_(rev, rev)]
        start, finish = rng.integers(0, 10, (2, n)).repeat(2, axis=1)

        def score(path):
            return (start[path[0]] + finish[path[-1]]
                    + sum(cost[i, j] for i, j in zip(path, path[1:])))

        # 固定第 0 组朝向，不固定它在整页中的行号。
        brute = sorted(score([2*i + sides[i] for i in order])
                       for order in permutations(range(n))
                       for sides in product(*([[0]] + [[0, 1]] * (n - 1))))
        path, best, gap = oriented_path(cost, start, finish)
        self.assertEqual(sorted(i // 2 for i in path), list(range(n)))
        self.assertEqual(score(path), best)
        self.assertEqual((best, gap), (brute[0], brute[1] - brute[0]))

    def test_mirrored_horizontal_same_vertical(self):
        pairs = {"right": [("001a", "002b"), ("002a", "001b")],
                 "down": [("003b", "004a"), ("003a", "004b")]}
        self.assertEqual(flip_evidence(pairs, "vertical"), pairs)
        self.assertEqual(flip_evidence(pairs, "horizontal"), {"right": [], "down": []})

    def test_reject_unequal_chains(self):
        cost = np.full((8, 8), 100.0)
        # 一片独立、三片相连，不应作为两个完整的二片行接受。
        cost[2, 4] = cost[5, 3] = cost[4, 6] = cost[7, 5] = 0
        margin = np.array([0, 0, 50, 0, 50, 50, 0, 50])
        self.assertIsNone(horizontal_paths(cost, margin, 2, 2))

    def test_segment_flip_reverses_column_order(self):
        grid = np.array([[0, 5, 3, 6]])
        cost = np.full((8, 8), 100.0)
        for i in (0, 2, 4):
            cost[i, i+2] = cost[i+3, i+1] = 0
        notes = refine(grid, cost, np.zeros_like(cost), np.zeros(8))
        self.assertEqual(len(notes), 1)
        self.assertEqual(grid.tolist(), [[0, 2, 4, 6]])

    def test_export_all_original_faces(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            main(["--output-dir", tmp])
            out = Path(tmp)
            report = json.loads((out / "attachment5.json").read_text("utf-8"))
            result = report["result"]
            self.assertEqual(result["stage"], "restored")
            self.assertEqual(result["manual_interventions"], [])
            self.assertGreater(result["row_order_gap"], 0)
            self.assertEqual(result["flip_evidence"]["horizontal"], {"right": 0, "down": 0})
            self.assertTrue(report["artifacts"]["mirror_verified"])
            front, back = result["order"]["A"], result["order"]["B"]
            self.assertEqual(back, [[other_side(s) for s in row[::-1]] for row in front])
            for side, order in result["order"].items():
                files = report["artifacts"]["pages"][side]
                self.assertEqual(np.shape(order), (11, 19))
                self.assertEqual(sorted(int(k[:3]) for row in order for k in row), list(range(209)))
                with (out / files["order_csv"]).open(encoding="utf-8-sig") as stream:
                    self.assertEqual(list(csv.reader(stream)), order)
                with Image.open(out / files["annotated"]) as sheet:
                    self.assertGreater(sheet.height, 1980)
                with Image.open(out / files["page"]) as page:
                    self.assertEqual(page.size, (1368, 1980))
                    pixels = np.asarray(page)
                    for i, row in enumerate(order):
                        for j, key in enumerate(row):
                            with Image.open(root / "data/attachment5" / f"{key}.bmp") as original:
                                np.testing.assert_array_equal(
                                    pixels[i*180:(i+1)*180, j*72:(j+1)*72],
                                    np.asarray(original.convert("L")),
                                )
            with (out / report["artifacts"]["pairs_csv"]).open(encoding="utf-8-sig") as stream:
                mapping = list(csv.reader(stream))[1:]
                self.assertEqual(len(mapping), 209)
                for piece, r1, c1, a, r2, c2, b in mapping:
                    self.assertEqual((a[:3], b[:3]), (piece, piece))
                    self.assertEqual(r1, r2)
                    self.assertEqual(int(c1) + int(c2), 20)
                    self.assertEqual(front[int(r1)-1][int(c1)-1] + ".bmp", a)
                    self.assertEqual(back[int(r2)-1][int(c2)-1] + ".bmp", b)
