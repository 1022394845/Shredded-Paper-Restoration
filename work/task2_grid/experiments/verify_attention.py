"""独立复核行内接缝。用合成文字训练，不用碎片原文或求解结果训练。"""

import argparse
import json
from pathlib import Path

import numpy as np

from shredrestore.models import CrossAttentionScorer
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.text_lines import synthetic_lines
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
HEIGHT, WIDTH = 60, 8
SEED, STEPS, BATCH = 42, 400, 64


class Verifier(nn.Module):
    """每侧边带编码为 20 个带位置的局部特征，跨切口注意力判断连续性。"""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(WIDTH, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 3, stride=3),
        )
        self.position = nn.Parameter(torch.randn(1, HEIGHT // 3, 32) * 0.1)
        self.head = CrossAttentionScorer(dim=32, heads=4)
        # 用局部分支保留一两个像素宽的笔画，避免分词时丢失精确对齐。
        self.stroke = nn.Sequential(
            nn.Conv1d(6, 32, 3, padding=1), nn.GELU(),
            nn.Conv1d(32, 16, 3, padding=1), nn.GELU(), nn.Conv1d(16, 1, 1),
        )

    def forward(self, right, left):
        # 将两条边都按“从切口向内”排列，保留纵向顺序。
        def tokens(band):
            return self.encoder(band.transpose(1, 2)).transpose(1, 2) + self.position
        seam = torch.cat((right[:, :, -3:], left[:, :, :3]), dim=2)
        local = self.stroke(seam.transpose(1, 2)).mean((1, 2))
        return local + self.head(tokens(right.flip(2)), tokens(left), "right")


def train(fonts):
    torch.manual_seed(SEED)
    lines = torch.from_numpy(synthetic_lines(fonts, SEED, HEIGHT)).float().div_(255)
    model = Verifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(STEPS):
        row = torch.randint(len(lines), (BATCH, 1))
        start = torch.randint(lines.shape[1] - 2 * WIDTH + 1, (BATCH, 1))
        patch = lines[row, :, start + torch.arange(2 * WIDTH)].transpose(1, 2)
        patch = patch.roll(step % HEIGHT, dims=1)
        right, left = patch.chunk(2, dim=2)
        # 正例共享实际切口。负例用另一处切口的左边带。
        logits = model(torch.cat((right, right)), torch.cat((left, left.roll(1, 0))))
        labels = torch.cat((torch.ones(BATCH), torch.zeros(BATCH)))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def audit(model, tiles, grid):
    checks = []
    for row in grid:
        keys = sorted(row)
        blocks = torch.from_numpy(np.stack([tiles[k] for k in keys]))
        windows = (1 - blocks.float() / 255).reshape(len(keys), -1, HEIGHT, blocks.shape[2])
        first, second = torch.where(~torch.eye(len(keys), dtype=torch.bool))
        right = windows[first, :, :, -WIDTH:].reshape(-1, HEIGHT, WIDTH)
        left = windows[second, :, :, :WIDTH].reshape(-1, HEIGHT, WIDTH)
        values = model(right, left).reshape(len(first), -1).mean(dim=1)
        scores = torch.full((len(keys), len(keys)), -torch.inf)
        scores[first, second] = values
        for a, b in zip(row, row[1:]):
            candidates = scores[keys.index(a)]
            rank = int((candidates >= candidates[keys.index(b)]).sum())
            checks.append({"left": a, "right": b, "rank": rank, "top": keys[int(candidates.argmax())]})
    return {
        "count": len(checks), "top1": sum(c["rank"] == 1 for c in checks),
        "top3": sum(c["rank"] <= 3 for c in checks), "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-font", default="times.ttf")
    parser.add_argument("--chinese-font", default="simsun.ttc")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/task2")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    fonts = [
        (args.english_font, "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ,.  "),
        (args.chinese_font, "计算机视觉与数学模型研究数据分析文字图像边缘纸张拼接复原算法判断方向顺序相邻位置。"),
    ]
    model = train(fonts)
    result = {"seed": SEED, "steps": STEPS, "batch_size": BATCH,
              "fonts": [name for name, _ in fonts], "pages": {}}
    for number in (3, 4):
        name = f"attachment{number}"
        page = json.loads((args.output_dir / f"{name}.json").read_text("utf-8"))
        tiles = load_tiles(args.data_dir / name, TaskConfig(**page["config"]))
        summary = audit(model, tiles, page["result"]["order"])
        result["pages"][name] = summary
        print(name, "Top-1", summary["top1"], "Top-3", summary["top3"], "/", summary["count"])
    write_report(args.output_dir / "attention_check.json", result)


if __name__ == "__main__":
    main()
