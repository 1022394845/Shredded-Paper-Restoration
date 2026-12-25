from torch import nn


class CrossAttentionScorer(nn.Module):
    """输入含位置编码的两组图像块特征 [B, N, D]，每对输出一个分数。"""

    def __init__(self, dim=768, heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.score = nn.ModuleDict({d: nn.Linear(dim, 1) for d in ("right", "down")})

    def forward(self, first, second, direction, padding_mask=None):
        context, _ = self.attention(
            first, second, second, key_padding_mask=padding_mask, need_weights=False
        )
        tokens = self.norm(first + context)
        return self.score[direction](tokens.mean(dim=1)).squeeze(-1)
