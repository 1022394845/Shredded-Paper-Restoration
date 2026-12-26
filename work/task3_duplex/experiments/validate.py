"""随机替换实体编号、逐片交换后缀，并模拟有真值的双面重切。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from shredrestore.matching import baseline
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.generate_synthetic import cut_grid
from work.task3_duplex.solver import solve

ROOT = Path(__file__).resolve().parents[3]
SEED = 2026


def check(tiles, truth, config, seed):
    rng = np.random.default_rng(seed)
    size = len(tiles) // 2
    mapping = rng.permutation(size)
    swap = rng.integers(0, 2, size)
    original = {
        f"{i:03d}{side}": f"{mapping[i]:03d}" + "ab"[j ^ swap[i]]
        for i in range(size) for j, side in enumerate("ab")
    }
    shuffled = {k: tiles[v] for k, v in original.items()}
    # 真值仅在新求解结束后用于比较。
    report = solve(shuffled, baseline(shuffled, config), config)
    grids = {
        side: np.array([[original[key] for key in row] for row in matrix])
        for side, matrix in report["order"].items()
    }
    # A、B 标签整体互换视为同一物理布局。
    if (grids["A"] == truth["A"]).sum() < (grids["B"] == truth["A"]).sum():
        grids["A"], grids["B"] = grids["B"], grids["A"]
    return {
        "seed": seed, "swapped_suffixes": int(swap.sum()),
        "positions": {side: int((grids[side] == truth[side]).sum()) for side in grids},
        "automatic_changes": report["automatic_changes"],
    }


def recut(config):
    tiles, truth = {}, {}
    for side, path in (("A", "task1/attachment2.png"), ("B", "task2/attachment4.png")):
        with Image.open(ROOT / "outputs" / path) as image:
            blocks = cut_grid(np.asarray(image), config.rows, config.columns)
        numbers = np.arange(config.rows * config.columns).reshape(config.rows, config.columns)
        if side == "B":
            numbers = numbers[:, ::-1]
        keys = np.array([[f"{i:03d}{side.lower()}" for i in row] for row in numbers])
        truth[side] = keys
        for idx in np.ndindex(numbers.shape):
            tiles[keys[idx]] = blocks[idx]
    return tiles, truth


def main():
    out = ROOT / "outputs/task3"
    report = json.loads((out / "attachment5.json").read_text("utf-8"))
    config = TaskConfig(**report["config"])
    tiles = load_tiles(ROOT / "data/attachment5", config)
    results = {
        "renumber": check(tiles, report["result"]["order"], config, SEED),
        "recut": check(*recut(config), config, SEED),
    }
    print(results)
    write_report(out / "validation.json", results)


if __name__ == "__main__":
    main()
