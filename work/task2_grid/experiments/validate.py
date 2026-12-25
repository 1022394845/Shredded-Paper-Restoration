"""用任务一复原页模拟重切，并检测附件 3、4 随机重编号后的稳定性。"""

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from shredrestore.matching import baseline
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.generate_synthetic import cut_grid
from work.task2_grid.solver import solve

ROOT = Path(__file__).resolve().parents[3]
SEED = 2026


def compare(actual, expected):
    def edges(grid):
        return set(zip(grid[:, :-1].ravel(), grid[:, 1:].ravel()))

    return {
        "positions": int((actual == expected).sum()),
        "horizontal": len(edges(actual) & edges(expected)),
        "vertical": len(edges(actual.T) & edges(expected.T)),
    }


def main():
    config = TaskConfig(**yaml.safe_load((ROOT / "work/task2_grid/config.yaml").read_text("utf-8")))
    out = ROOT / "outputs/task2"
    size = config.rows * config.columns
    report = {"seed": SEED, "recut": {}, "renumber": {}}
    for n in (1, 2, 3, 4):
        name = f"attachment{n}"
        if n <= 2:
            with Image.open(ROOT / "outputs/task1" / f"{name}.png") as page:
                blocks = cut_grid(np.asarray(page), config.rows, config.columns)
            tiles = blocks.reshape(size, config.height, config.width)
            expected = np.arange(size).reshape(config.rows, config.columns)
            mode = "recut"
        else:
            tiles = np.stack(list(load_tiles(ROOT / "data" / name, config).values()))
            previous = json.loads((out / f"{name}.json").read_text("utf-8"))
            expected = np.asarray(previous["result"]["order"], dtype=int)
            mode = "renumber"
        mapping = np.random.default_rng(SEED).permutation(size)
        shuffled = {f"{i:03d}": tiles[k] for i, k in enumerate(mapping)}
        result = solve(shuffled, baseline(shuffled, config), config)
        actual = mapping[np.asarray(result["order"], dtype=int)]
        report[mode][name] = compare(actual, expected)
        print(mode, name, report[mode][name])
    write_report(out / "validation.json", report)


if __name__ == "__main__":
    main()
