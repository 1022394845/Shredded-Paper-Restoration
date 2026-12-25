import unittest
from itertools import permutations

import numpy as np

from shredrestore.optimization.path import held_karp
from shredrestore.preprocessing import TaskConfig
from work.task1_strip.solver import solve


class PathTests(unittest.TestCase):
    def test_best_two_against_exhaustive_search(self):
        rng = np.random.default_rng(42)
        for n in range(2, 8):
            for _ in range(4):
                costs = rng.integers(0, 25, size=(n, n))
                left, right = rng.integers(0, 15, size=(2, n))

                def score(path):
                    return (left[path[0]] + right[path[-1]]
                            + sum(costs[i, j] for i, j in zip(path, path[1:])))

                path, best, second = held_karp(costs, left, right)
                expected = sorted(map(score, permutations(range(n))))
                self.assertEqual(sorted(path), list(range(n)))
                self.assertEqual(score(path), best)
                self.assertEqual([best, second], expected[:2])

    def test_single_strip(self):
        self.assertEqual(held_karp([[0]], [7], [3]), ([0], 10, None))

    def test_equal_cost_is_ambiguous(self):
        config = TaskConfig([1], 1, 4, 8, 64, False, 128)
        tiles = {str(i): np.full((64, 8), 255, np.uint8) for i in range(4)}
        result = solve(tiles, {"right": []}, config)
        self.assertEqual(result["gap"], 0)
        self.assertEqual(result["stage"], "ambiguous")

    def test_unknown_order_without_mutual_candidates(self):
        config = TaskConfig([1], 1, 5, 8, 64, False, 128)
        # 生成已知顺序的页面，左右外缘留白，内部相邻边列共享不同的墨迹。
        rng = np.random.default_rng(19)
        sides = rng.choice([0, 255], size=(6, 64)).astype(np.uint8)
        sides[[0, -1]] = 255
        truth = ["004", "001", "003", "000", "002"]
        tiles = {}
        for i, key in enumerate(truth):
            tile = np.full((64, 8), 255, np.uint8)
            tile[:, 0], tile[:, -1] = sides[i:i + 2]
            tiles[key] = tile
        result = solve(dict(reversed(list(tiles.items()))), {"right": []}, config)
        self.assertEqual(result["order"], truth)
        self.assertEqual(result["cost"], 0)
        self.assertGreater(result["gap"], 0)
        self.assertFalse(result["matches_mutual_chain"])
