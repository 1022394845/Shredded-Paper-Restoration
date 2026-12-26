import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shredrestore.preprocessing import TaskConfig
from shredrestore.optimization.duplex import IncompleteChains
from shredrestore.review import review, Reviewer, preview, solve_with_recovery


class SeamOracle:
    """测试用的已知左右连接，按编号递增，反面递减。"""

    info = {"version": "fixture"}

    def score(self, tiles, pairs, names):
        def value(i, j):
            step = -1 if i.endswith("b") else 1
            return -abs(int(i[:3]) + step - int(j[:3]))
        return {name: np.array([value(i, j) for i, j in pairs]) for name in names}


class ReviewTests(unittest.TestCase):
    def test_recovery_only_on_incomplete_duplex_chains(self):
        cfg = TaskConfig([5], 2, 3, 24, 60, True, 128)
        tiles = {f"{i:03}{s}": None for i in range(6) for s in "ab"}

        def recoverable(tiles, pairs, cfg, *, learned_cost=None):
            if learned_cost is None:
                raise IncompleteChains()
            self.assertEqual(learned_cost.shape, (12, 12))
            self.assertEqual(learned_cost[0, 1], 0)
            self.assertGreater(learned_cost[0, 2], 0)
            return {}

        recovered = solve_with_recovery(recoverable, tiles, {}, cfg, SeamOracle)
        self.assertEqual(recovered["stage"], "ambiguous")
        self.assertEqual(recovered["recovery"]["pairs"], 120)
        with self.assertRaises(IncompleteChains):
            solve_with_recovery(recoverable, tiles, {}, cfg, lambda: None)

        def invalid(*args):
            raise ValueError("bad input")

        with self.assertRaisesRegex(ValueError, "bad input"):
            solve_with_recovery(invalid, tiles, {}, cfg, SeamOracle)

    def setUp(self):
        self.cfg = TaskConfig([1], 2, 6, 24, 60, False, 128)
        self.tiles = {}
        for i in range(12):
            a = np.full((60, 24), 255, dtype=np.uint8)
            a[4:-4, :10] = 255 - 35 * (i % 6)
            a[4:-4, -10:] = 255 - 35 * ((i+1) % 6)
            self.tiles[f"{i:03}"] = a
        self.rows = [list(self.tiles)[:6], list(self.tiles)[6:]]
        self.pairs = {"right": [(i, j) for row in self.rows for i, j in zip(row, row[1:])]}
        self.result = {"order": self.rows, "stage": "restored"}

    def test_gating_and_fallback(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.pt"
            auto = Reviewer("auto", missing)
            args = (self.tiles, self.result, self.pairs, self.cfg)
            self.assertEqual(auto(*args)["status"], "clear")
            self.assertNotIn("models", vars(auto))
            self.result["stage"] = "ambiguous"
            self.assertEqual(auto(*args)["status"], "unavailable")
            self.assertEqual(Reviewer("off", missing)(*args)["status"], "disabled")
            with self.assertRaises(RuntimeError):
                Reviewer("required", missing)(*args)

    def test_proposal_does_not_modify_base(self):
        self.rows[0][1], self.rows[0][5] = self.rows[0][5], self.rows[0][1]
        before = deepcopy(self.result)
        report = review(self.tiles, self.result, self.pairs, self.cfg, SeamOracle())
        self.assertEqual(self.result, before)
        self.assertGreater(report["alerts"], 0)
        self.assertEqual(report["candidate_order"][0], sorted(self.rows[0]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.png"
            preview(path, self.tiles, report)
            self.assertTrue(path.is_file())

    def test_duplex_proposal_mirrors_columns(self):
        tiles = {k+side: (v if side == "a" else v[:, ::-1]) for k, v in self.tiles.items()
                 for side in "ab"}
        self.rows[0][1], self.rows[0][5] = self.rows[0][5], self.rows[0][1]
        order = {"A": [[k+"a" for k in row] for row in self.rows],
                 "B": [[k+"b" for k in reversed(row)] for row in self.rows]}
        cfg = TaskConfig([5], 2, 6, 24, 60, True, 128)
        report = review(tiles, dict(self.result, order=order), {"right": []}, cfg, SeamOracle())
        proposal = report["candidate_order"]
        self.assertEqual(proposal["A"][0], sorted(order["A"][0]))
        self.assertEqual(proposal["B"][0], sorted(order["B"][0], reverse=True))

    def test_blank_rejects_tied_candidates(self):
        class Tied(SeamOracle):
            def score(self, tiles, pairs, names):
                return {name: np.zeros(len(pairs)) for name in names}
        report = review(self.tiles, self.result, {"right": []}, self.cfg, Tied())
        self.assertEqual(report["alerts"], 10)
        self.assertFalse(report["proposals"])

    @unittest.skipUnless(find_spec("torch"), "需要 PyTorch")
    def test_hard_negatives_and_model_loading(self):
        from training.train_review import candidate_batch
        from shredrestore.models.verifier import LocalOnly, Verifier
        from shredrestore.models.inference import ReviewModels
        import torch
        torch.manual_seed(44)
        lines = torch.rand(4, 60, 1024)
        right, left = candidate_batch(lines, 6)
        self.assertEqual(tuple(left.shape), (6, 4, 60, 8))
        self.assertFalse((left[:, :1] == left[:, 1:]).all(-1).all(-1).any())
        self.assertEqual(tuple(right.shape), (6, 60, 8))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            torch.save({"version": 1, "local": LocalOnly().stroke.state_dict(),
                        "ranked": Verifier().state_dict(), "attention": Verifier().state_dict(),
                        "steps": 0, "rank_steps": 0, "fonts": [], "seed": 44}, path)
            models = ReviewModels(path)
            scores = models.score(self.tiles, self.pairs["right"], models.models)
            self.assertTrue(all(v.shape == (10,) and np.isfinite(v).all() for v in scores.values()))
