from .transformer import CrossAttentionScorer
import torch
from torch import nn

HEIGHT, WIDTH = 60, 8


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


class LocalOnly(Verifier):
    """同一初始化及采样序列，只训练局部卷积分支。"""

    def forward(self, right, left):
        seam = torch.cat((right[:, :, -3:], left[:, :, :3]), dim=2)
        return self.stroke(seam.transpose(1, 2)).mean((1, 2))
