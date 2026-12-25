import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shredrestore.matching import EdgeMatcher, mutual_pairs
from shredrestore.optimization import single_chain
from shredrestore.preprocessing import TaskConfig, load_tiles
from training.dataset import positive_bands
from training.generate_synthetic import cut_grid


class CoreTests(unittest.TestCase):
    def test_incomplete_duplex_pair(self):
        config = TaskConfig([5], 1, 1, 72, 180, True, 128)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "000a.bmp").touch()
            with self.assertRaisesRegex(ValueError, "000b"):
                load_tiles(folder, config)

    def test_ambiguous_edges(self):
        tiles = {k: np.zeros((5, 3), dtype=np.uint8) for k in ["000", "001", "002"]}
        self.assertEqual(mutual_pairs(list(tiles), EdgeMatcher(tiles, 128), "right"), [])

    def test_two_faces_never_neighbors(self):
        tiles = {k: np.zeros((5, 3), dtype=np.uint8) for k in ["000a", "000b"]}
        self.assertEqual(mutual_pairs(list(tiles), EdgeMatcher(tiles, 128), "down"), [])

    def test_reject_disconnected_cycle(self):
        ids = ["000", "001", "002"]
        self.assertIsNone(single_chain(ids, [("000", "001"), ("001", "000")]))
        self.assertEqual(single_chain(ids, [("001", "002"), ("000", "001")]), ids)

    def test_grid_and_neighbor_labels(self):
        page = np.arange(48).reshape(6, 8)
        grid = cut_grid(page, 2, 2)
        a, b = positive_bands(grid, "right", width=1)
        np.testing.assert_array_equal(a + 1, b)
        a, b = positive_bands(grid, "down", width=1)
        np.testing.assert_array_equal(a + 8, b)
        with self.assertRaises(ValueError):
            cut_grid(page, 2, 3)
