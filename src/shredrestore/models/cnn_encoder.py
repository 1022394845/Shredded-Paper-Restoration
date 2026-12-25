import torch.nn.functional as F
from torch import nn


class EdgeEncoder(nn.Module):
    """输入 [批量, 1, 高, 宽] 的边带，输出归一化方向向量。"""

    def __init__(self, dim=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.heads = nn.ModuleDict({
            side: nn.Linear(32 * 4 * 4, dim) for side in ("left", "right", "up", "down")
        })

    def forward(self, band, side):
        return F.normalize(self.heads[side](self.backbone(band)), dim=-1)
