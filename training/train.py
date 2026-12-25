"""运行一次训练管线自检，不读取附件或保存权重。"""

import argparse

from shredrestore.models import EdgeEncoder
import torch

from .dataset import positive_bands
from .generate_synthetic import cut_grid
from .losses import adjacency_loss


def train_step(model, optimizer, grid):
    model.train()
    optimizer.zero_grad()
    losses = []
    for direction in ("right", "down"):
        a, b = positive_bands(grid, direction)
        losses.append(adjacency_loss(model, a, b, direction))
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise ValueError("损失为非有限值")
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    torch.manual_seed(42)
    model = EdgeEncoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    grid = cut_grid(torch.rand(3 * 180, 4 * 72), rows=3, columns=4)
    loss = train_step(model, optimizer, grid)
    print(f"训练管线自检通过 | 随机张量 | 单步 InfoNCE = {loss:.4f}")


if __name__ == "__main__":
    main()
