"""合成训练文字行及验证页面，按网格切片、打乱并记录真值。"""

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def synthetic_lines(fonts, seed, height=60):
    """生成完整文字行，供训练时随机抽取切口。"""
    rng = random.Random(seed)
    rows = []
    for font_path, alphabet in fonts:
        for size in (28, 34, 40, 46):
            font = ImageFont.truetype(str(font_path), size)
            for _ in range(20):
                line = Image.new("L", (1024, height), 0)
                text = "".join(rng.choices(alphabet, k=90))
                ImageDraw.Draw(line).text((0, height // 2), text, fill=255, font=font, anchor="lm")
                rows.append(np.asarray(line))
    if not rows:
        raise ValueError("请指定中英文字体")
    return np.stack(rows)


def cut_grid(page, rows=11, columns=19):
    height, width = page.shape
    if rows < 1 or columns < 1 or height % rows or width % columns:
        raise ValueError("页面必须能被网格整除")
    blocks = page.reshape(rows, height // rows, columns, width // columns)
    return blocks.swapaxes(1, 2)


CN = "春江花月夜山川遥望云海灯火长街城南风雨浦岸落叶归来书中白鹭明日园林湖水清泉"
EN = "morning valley window journey willow beyond garden river light quiet station village autumn summer".split()


def page(seed, font, chinese):
    rng = np.random.default_rng(seed)
    image = Image.new("L", (1368, 1980), 255)
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(font, 38 if chinese else 41)
    for n, y in enumerate(range(93, 1910, 67 if chinese else 61)):
        text = "".join(rng.choice(list(CN), 40)) if chinese else " ".join(rng.choice(EN, 20))
        draw.text((106 if n % 8 == 0 else 38, y), text, fill=0, font=face, anchor="lm")
        draw.rectangle((1330, y-30, 1367, y+30), fill=255)
    return np.asarray(image)


def scramble(pages, cfg, seed):
    rng = np.random.default_rng(seed)
    size = cfg.rows * cfg.columns
    order = rng.permutation(size).reshape(cfg.rows, cfg.columns)
    flip = rng.integers(0, 2, size)
    tiles, truth = {}, []
    for side, image in enumerate(pages):
        blocks = cut_grid(image, cfg.rows, cfg.columns)
        numbers = order if side == 0 else order[:, ::-1]
        ids = np.empty(numbers.shape, dtype="U4")
        for index in np.ndindex(numbers.shape):
            number = numbers[index]
            suffix = "ab"[side ^ flip[number]] if cfg.duplex else ""
            key = f"{number:03d}{suffix}"
            ids[index] = key
            tiles[key] = blocks[index]
        truth.append(ids)
    return dict(sorted(tiles.items())), truth
