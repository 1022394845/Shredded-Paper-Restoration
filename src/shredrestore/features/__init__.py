"""将二值边界存为整数，以 XOR 和 bit_count 快速计算汉明距离。"""

import numpy as np


def edge_bits(tile: np.ndarray, threshold: int) -> dict[str, int]:
    edges = {"left": tile[:, 0], "right": tile[:, -1], "up": tile[0], "down": tile[-1]}
    return {
        side: int.from_bytes(np.packbits(line < threshold).tobytes(), "big")
        for side, line in edges.items()
    }
