"""按方向计算接缝分数，保留互为唯一最佳的候选。"""

from typing import Protocol

import numpy as np

OPPOSITE = {"right": "left", "down": "up"}
Pair = tuple[str, str]


def edge_bits(tile: np.ndarray, threshold: int) -> dict[str, int]:
    edges = {"left": tile[:, 0], "right": tile[:, -1], "up": tile[0], "down": tile[-1]}
    return {
        side: int.from_bytes(np.packbits(line < threshold).tobytes(), "big")
        for side, line in edges.items()
    }


class Matcher(Protocol):
    def predict(self, first: str, second: str, direction: str) -> float:
        """输入面图编号，得分越高越适合相邻。"""
        ...


class EdgeMatcher:
    def __init__(self, tiles, threshold: int):
        self.edges = {key: edge_bits(tile, threshold) for key, tile in tiles.items()}

    def predict(self, first: str, second: str, direction: str) -> float:
        a = self.edges[first][direction]
        b = self.edges[second][OPPOSITE[direction]]
        return -(a ^ b).bit_count()


def mutual_pairs(ids: list[str], matcher: Matcher, direction: str) -> list[Pair]:
    # 并列最优时清空候选，避免编号顺序影响结果。
    forward, backward = {}, {}

    def consider(table, key, neighbor, score):
        if key not in table or score > table[key][0]:
            table[key] = (score, neighbor)
        elif score == table[key][0]:
            table[key] = (score, None)

    for first in ids:
        for second in ids:
            if first[:3] == second[:3]:
                continue
            score = matcher.predict(first, second, direction)
            consider(forward, first, second, score)
            consider(backward, second, first, score)
    return [
        (i, j) for i, (_, j) in forward.items()
        if j is not None and backward[j][1] == i
    ]


def baseline(tiles, config) -> dict[str, list[Pair]]:
    matcher = EdgeMatcher(tiles, config.ink_threshold)
    directions = ("right", "down") if config.rows > 1 else ("right",)
    return {
        d: [
            (i, j) for i, j in mutual_pairs(list(tiles), matcher, d)
            if matcher.edges[i][d] and matcher.edges[j][OPPOSITE[d]]
        ]
        for d in directions
    }
