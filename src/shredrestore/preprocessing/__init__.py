"""按附件清单读取和校验原始碎片。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TaskConfig:
    attachments: list[int]
    rows: int
    columns: int
    width: int
    height: int
    duplex: bool
    ink_threshold: int

    def __post_init__(self):
        if not self.attachments or not all(type(n) is int and n > 0 for n in self.attachments):
            raise ValueError("attachments 必须包含正整数编号")
        if min(self.width, self.height, self.columns, self.rows) < 1:
            raise ValueError("尺寸及行列数必须为正数")
        if type(self.duplex) is not bool or not 1 <= self.ink_threshold <= 255:
            raise ValueError("请检查 duplex 和 ink_threshold")


def load_tiles(folder: Path, config: TaskConfig) -> dict[str, np.ndarray]:
    suffixes = ("a", "b") if config.duplex else ("",)
    expected = {
        f"{i:03d}{side}" for i in range(config.rows * config.columns) for side in suffixes
    }
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() == ".bmp")
    actual = {f.stem for f in files}
    if actual != expected or len(actual) != len(files):
        raise ValueError(
            f"{folder} 编号异常，缺少 {sorted(expected - actual)[:5]}，"
            f"多出 {sorted(actual - expected)[:5]}，重复 {len(files) - len(actual)} 个"
        )
    tiles = {}
    for path in files:
        with Image.open(path) as img:
            if img.format != "BMP" or img.size != (config.width, config.height):
                raise ValueError(f"{path} 格式或尺寸不匹配，读到 {img.format} {img.size}")
            tiles[path.stem] = np.asarray(img.convert("L"))
    return tiles
