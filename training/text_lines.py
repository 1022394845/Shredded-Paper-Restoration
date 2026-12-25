"""仅使用本地字体合成训练文字，不读取附件。"""

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def synthetic_lines(fonts, seed, height=60):
    """先生成完整行，再随机选切点；不读取真实附件或其复原顺序。"""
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
