"""训练可复用的局部 CNN 与困难候选排序器，仅使用合成字行。"""

import argparse
from copy import deepcopy
from pathlib import Path

from shredrestore.models.verifier import HEIGHT, WIDTH, LocalOnly, Verifier
from training.synthetic import synthetic_lines
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SEED, STEPS, BATCH = 42, 400, 64
RANK_STEPS = 160
FONTS = [
    ("times.ttf", "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ,.  "),
    ("simsun.ttc", "计算机视觉与数学模型研究数据分析文字图像边缘纸张拼接复原算法判断方向顺序相邻位置。"),
]


def train(fonts, *, model_factory=Verifier):
    torch.manual_seed(SEED)
    lines = torch.from_numpy(synthetic_lines(fonts, SEED, HEIGHT)).float().div_(255)
    model = model_factory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    span = lines.size(2)
    for step in range(STEPS):
        row = torch.randint(len(lines), (BATCH, 1))
        start = torch.randint(span - 2 * WIDTH + 1, (BATCH, 1))
        patch = lines[row, :, start + torch.arange(2 * WIDTH)].transpose(1, 2)
        patch = patch.roll(step % HEIGHT, dims=1)
        right, left = patch.chunk(2, dim=2)
        # 正例共享实际切口。负例用另一处切口的左边带。
        logits = model(torch.cat((right, right)), torch.cat((left, left.roll(1, 0))))
        labels = torch.cat((torch.ones(BATCH), torch.zeros(BATCH)))
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def candidate_batch(lines, size=32):
    """同一行内抽取 12 个互不重叠的切口，选边界最相似的 3 个错误左边带。"""
    rows = torch.randint(len(lines), (size, 1, 1))
    stride = lines.shape[2] // 12
    starts = (torch.arange(12) * stride + torch.randint(stride - 2 * WIDTH + 1, (size, 12)))
    patches = lines[rows, :, starts[..., None] + torch.arange(2 * WIDTH)].transpose(-1, -2)
    right = patches[:, 0, :, :WIDTH]
    choices = patches[:, :, :, WIDTH:]
    distance = (right[:, None, :, -1] - choices[:, 1:, :, 0]).abs().sum(-1)
    # 排除与正样本逐像素相同的片段，空白切口不强行排序。
    duplicate = (choices[:, 1:] == choices[:, :1]).all(-1).all(-1)
    distance[duplicate] = torch.inf
    values, indices = distance.topk(3, largest=False)
    valid = values[:, -1].isfinite() & (right[:, :, -2:].sum((1, 2)) > 0)
    hard = choices[torch.arange(size)[:, None], indices + 1]
    return right[valid], torch.cat((choices[:, :1], hard), dim=1)[valid]


def finetune(model, fonts):
    torch.manual_seed(SEED + 1)
    lines = torch.from_numpy(synthetic_lines(fonts, SEED + 1, HEIGHT)).float() / 255
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    for step in range(RANK_STEPS):
        right, left = candidate_batch(lines)
        if not len(right):
            continue
        logits = model(right.repeat_interleave(4, 0).roll(step % HEIGHT, 1),
                       left.flatten(0, 1).roll(step % HEIGHT, 1)).reshape(-1, 4)
        loss = F.cross_entropy(logits, torch.zeros(len(right), dtype=torch.long))
        if not torch.isfinite(loss):
            raise ValueError("排序损失异常")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/review.pt")
    parser.add_argument("--english-font", default=FONTS[0][0])
    parser.add_argument("--chinese-font", default=FONTS[1][0])
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    fonts = [(args.english_font, FONTS[0][1]), (args.chinese_font, FONTS[1][1])]
    local = train(fonts, model_factory=LocalOnly)
    full = train(fonts)
    ranked = finetune(deepcopy(full), fonts)
    state = {"version": 1, "seed": SEED, "steps": STEPS, "rank_steps": RANK_STEPS,
             "fonts": [f for f, _ in fonts], "local": local.stroke.state_dict(),
             "attention": full.state_dict(), "ranked": ranked.state_dict()}
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.checkpoint)
    print("已保存", args.checkpoint)


if __name__ == "__main__":
    main()
