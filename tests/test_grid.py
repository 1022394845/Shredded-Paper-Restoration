import unittest
from itertools import permutations

import numpy as np

from shredrestore.matching.grid import profile_distance, seam_cost
from shredrestore.optimization.grid import assign_rows
from shredrestore.optimization.path import held_karp


class GridTests(unittest.TestCase):
    def test_path_with_position_cost(self):
        rng = np.random.default_rng(19)
        n = 6
        edge, position = rng.integers(0, 33, size=(2, n, n))
        start, finish = rng.integers(0, 15, size=(2, n))

        def total(path):
            return (start[path[0]] + finish[path[-1]]
                    + sum(edge[i, j] for i, j in zip(path, path[1:]))
                    + sum(position[i, j] for i, j in enumerate(path)))

        path, best, second = held_karp(edge, start, finish, position_cost=position)
        scores = sorted(map(total, permutations(range(n))))
        self.assertEqual(scores[:2], [best, second])
        self.assertEqual(total(path), best)

    def test_unconnected_loop(self):
        # 三片链、单片链与一个二元环。环应按文字带分配给单片链。
        h = np.full((6, 6), 99.0)
        h[0, 1] = h[1, 2] = h[4, 5] = h[5, 4] = 0
        start = np.array([0, 80, 80, 0, 80, 80])
        end = np.array([80, 80, 0, 0, 80, 80])
        d = profile_distance(np.array([[0, 1]] * 3 + [[1, 0]] * 3))
        rows, repair, _ = assign_rows(h, start, end, d, 2, 3)
        self.assertEqual({tuple(sorted(row)) for row in rows}, {(0, 1, 2), (3, 4, 5)})
        self.assertEqual(repair.sum(), 1)

    def test_reconnect_long_and_short_chains(self):
        h = np.full((6, 6), 99.0)
        h[0, 5] = h[3, 4] = h[4, 1] = h[1, 2] = 0
        h[0, 1] = h[4, 5] = 1
        start = np.array([0, 80, 80, 0, 80, 80])
        end = np.array([80, 80, 0, 80, 80, 0])
        rows, _, lengths = assign_rows(h, start, end, np.zeros_like(h), 2, 3)
        self.assertEqual(sorted(lengths), [2, 4])
        self.assertEqual(set(map(tuple, rows)), {(0, 1, 2), (3, 4, 5)})

    def test_flat_and_continuous_edges(self):
        ink = np.zeros((3, 12, 4))
        ink[0, :, -2:] = 1
        ink[1, :, :2] = 1
        costs = seam_cost(ink)
        self.assertEqual(costs[0, 1], 0)
        self.assertGreater(costs[0, 2], 0)
        self.assertTrue(np.all(costs >= 0))
