import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from PIL import Image

from shredrestore.matching import baseline
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.runner import run
from work.task1_strip import main as strip
from work.task2_grid import main as grid
from work.task3_duplex import main as duplex


class AttachmentTests(unittest.TestCase):
    # 用户确认的五组回归参照。仅在测试里读取，不传给复原过程。
    reference = json.loads(Path(__file__).with_name("reference_orders.json").read_text("utf-8"))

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
                self.assertEqual(order, self.reference[name])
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
        root = Path(__file__).resolve().parents[1]
        expected = {3: (154, 71, 68, []), 4: (130, 44, 63, [1, 11])}
        with TemporaryDirectory() as tmp:
            grid.main(["--output-dir", tmp])
            for n, (right, down, pitch, repairs) in expected.items():
                name = f"attachment{n}"
                report = json.loads((Path(tmp) / f"{name}.json").read_text("utf-8"))
                self.assertEqual(report["candidate_counts"], {"right": right, "down": down})
                result, files = report["result"], report["artifacts"]
                self.assertEqual(result["text_pitch_px"], pitch)
                self.assertEqual([item["row"] for item in result["row_repairs"]], repairs)
                self.assertGreater(result["row_order_gap"], 0)
                self.assertEqual(result["manual_interventions"], [])
                order = result["order"]
                self.assertEqual(order, self.reference[name])
                self.assertEqual(np.shape(order), (11, 19))
                self.assertEqual(sorted(np.ravel(order)), [f"{i:03d}" for i in range(209)])
                self.assertEqual(np.shape(result["horizontal_costs"]), (11, 18))
                self.assertEqual(np.shape(result["vertical_costs"]), (10, 19))
                with (Path(tmp) / files["order_csv"]).open(encoding="utf-8-sig") as stream:
                    self.assertEqual(list(csv.reader(stream)), order)
                with Image.open(Path(tmp) / files["annotated"]) as annotated:
                    self.assertGreater(annotated.height, 1980)
                with Image.open(Path(tmp) / files["page"]) as page:
                    self.assertEqual(page.size, (1368, 1980))
                    pixels = np.asarray(page)
                    for i, row in enumerate(order):
                        for j, key in enumerate(row):
                            with Image.open(root / "data" / name / f"{key}.bmp") as source:
                                np.testing.assert_array_equal(
                                    pixels[i*180:(i+1)*180, j*72:(j+1)*72],
                                    np.asarray(source.convert("L")),
                                )

    def test_duplex(self):
        report, = self.reports(duplex)
        self.assertEqual(report["images"], 418)
        self.assertEqual(report["result"]["order"], self.reference["attachment5"])
        self.assertEqual(report["candidate_counts"], {"right": 231, "down": 132})
        supported = report["result"]["supported"]
        self.assertEqual(len(supported["right"]), 136)
        self.assertEqual(len(supported["down"]), 68)

    def test_renumbered_grids(self):
        """重编号并随机交换双面后缀，求解完成后再映射回原始编号。"""
        root = Path(__file__).resolve().parents[1]
        for module in (grid, duplex):
            path = Path(module.__file__).with_name("config.yaml")
            cfg = TaskConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))
            count = cfg.rows * cfg.columns
            for n in cfg.attachments:
                with self.subTest(attachment=n):
                    name = f"attachment{n}"
                    tiles = load_tiles(root / "data" / name, cfg)
                    rng = np.random.default_rng(2026)
                    perm = rng.permutation(count)
                    swaps = rng.integers(0, 2, count)
                    mapping = {}
                    for i, old in enumerate(perm):
                        for k, side in enumerate("ab" if cfg.duplex else [""]):
                            original = "ab"[k ^ swaps[i]] if cfg.duplex else ""
                            mapping[f"{i:03d}{side}"] = f"{old:03d}{original}"
                    shuffled = {new: tiles[old] for new, old in mapping.items()}
                    order = module.solve(shuffled, baseline(shuffled, cfg), cfg)["order"]
                    expected = self.reference[name]
                    if cfg.duplex:
                        self.assertIn(mapping[order["A"][0][0]], [p[0][0] for p in expected.values()])
                        for face in order.values():
                            restored = [[mapping[k] for k in row] for row in face]
                            self.assertIn(restored, expected.values())
                    else:
                        self.assertEqual([[mapping[k] for k in row] for row in order], expected)
