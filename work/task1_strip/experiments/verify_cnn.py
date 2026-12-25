"""用独立生成的排版样本训练方向编码器，并对整页接缝做盲检。"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

from shredrestore.models import EdgeEncoder
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.losses import adjacency_loss
import torch


ROOT = Path(__file__).resolve().parents[3]
WINDOW = 60
BAND = 8
SEED = 42
STEPS = 240
BATCH_SIZE = 64


def synthetic_lines(fonts, seed):
    """先生成完整行，再随机选切点；不读取真实附件或其复原顺序。"""
    rng = random.Random(seed)
    rows = []
    for font_path, alphabet in fonts:
        for size in (28, 34, 40, 46):
            font = ImageFont.truetype(str(font_path), size)
            for _ in range(20):
                line = Image.new("L", (1024, WINDOW), 0)
                text = "".join(rng.choices(alphabet, k=90))
                ImageDraw.Draw(line).text((0, 30), text, fill=255, font=font, anchor="lm")
                rows.append(np.asarray(line))
    if not rows:
        raise ValueError("请指定中英文字体")
    return torch.from_numpy(np.stack(rows)).float().div_(255)


def train(fonts):
    torch.manual_seed(SEED)
    lines = synthetic_lines(fonts, SEED)
    model = EdgeEncoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(STEPS):
        rows = torch.randint(len(lines), (BATCH_SIZE,))
        x = torch.randint(lines.size(2) - 2 * BAND + 1, (BATCH_SIZE, 1))
        windows = lines[rows[:, None], :, x + torch.arange(2 * BAND)].transpose(1, 2)
        # 把切口两侧一起平移，打散行基线相对窗口的位置。
        windows = windows.roll(int(torch.randint(WINDOW, (1,)).item()), dims=1)
        right, left = windows.unsqueeze(1).chunk(2, dim=3)
        loss = adjacency_loss(model, right, left, "right")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def rank_neighbors(model, tiles):
    """对同一高度窗口比较余弦相似度，不输入拼接顺序。"""
    ids = sorted(tiles)
    pages = 1 - torch.from_numpy(np.stack([tiles[k] for k in ids])).float() / 255
    if pages.shape[1] % WINDOW or pages.shape[2] < BAND:
        raise ValueError("纸条高度须为窗口高度的整数倍，且宽度不能小于边带")

    def embed(band, side):
        blocks = band.reshape(-1, 1, WINDOW, BAND)
        return model(blocks, side).reshape(len(ids), -1, model.heads[side].out_features)

    right = embed(pages[:, :, -BAND:], "right")
    left = embed(pages[:, :, :BAND], "left")
    scores = torch.einsum("ikd,jkd->ij", right, left) / right.size(1)
    scores.fill_diagonal_(-torch.inf)
    return {
        name: [ids[j] for j in scores[i].argsort(descending=True).tolist() if j != i]
        for i, name in enumerate(ids)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-font", default="times.ttf")
    parser.add_argument("--chinese-font", default="simsun.ttc")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/task1")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    fonts = [
        (args.english_font, "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ,.  "),
        (args.chinese_font, "计算机视觉与数学模型研究数据分析文字图像边缘纸张拼接复原算法判断方向顺序相邻位置。"),
    ]
    model = train(fonts)
    config = TaskConfig(**yaml.safe_load((ROOT / "work/task1_strip/config.yaml").read_text("utf-8")))
    result = {
        "seed": SEED, "steps": STEPS, "batch_size": BATCH_SIZE, "window": WINDOW,
        "band": BAND, "fonts": [f for f, _ in fonts], "pages": {},
    }
    for number in config.attachments:
        name = f"attachment{number}"
        rankings = rank_neighbors(model, load_tiles(ROOT / "data" / name, config))
        report = json.loads((args.output_dir / f"{name}.json").read_text("utf-8"))
        order = report["result"]["order"]
        ranks = [rankings[a].index(b) + 1 for a, b in zip(order, order[1:])]
        result["pages"][name] = {
            "reference_order": order, "ranks": ranks, "top1_agreement": ranks.count(1),
            "top3_agreement": sum(r <= 3 for r in ranks), "top_choices": {
                key: values[:3] for key, values in rankings.items()
            },
        }
        print(name, "Top-1", ranks.count(1), "Top-3", sum(r <= 3 for r in ranks), ranks)
    write_report(args.output_dir / "cnn_check.json", result)


if __name__ == "__main__":
    main()
