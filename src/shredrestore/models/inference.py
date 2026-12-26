"""从本地模型检查点加载接缝复核器。"""

import numpy as np

from .verifier import HEIGHT, WIDTH, LocalOnly, Verifier
import torch


class ReviewModels:
    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError("复核权重版本不匹配")
        self.info = {k: state[k] for k in ("version", "seed", "steps", "rank_steps", "fonts")}
        self.models = {"local": LocalOnly(), "attention": Verifier(), "ranked": Verifier()}
        for key, model in self.models.items():
            (model.stroke if key == "local" else model).load_state_dict(state[key])
            model.eval()

    @torch.inference_mode()
    def score(self, tiles, pairs, names):
        """仅计算请求的有向接缝，返回各窗口平均 logit。"""
        scores = {name: [] for name in names}
        for offset in range(0, len(pairs), 128):
            chunk = pairs[offset:offset + 128]
            def windows(blocks):
                x = torch.from_numpy(np.stack(blocks)).float()
                return (1 - x / 255).reshape(-1, HEIGHT, WIDTH)
            a = windows([tiles[i][:, -WIDTH:] for i, _ in chunk])
            b = windows([tiles[j][:, :WIDTH] for _, j in chunk])
            for key in names:
                logits = self.models[key](a, b).reshape(len(chunk), -1).mean(1)
                if not torch.isfinite(logits).all():
                    raise ValueError("模型评分出现非有限值")
                scores[key].extend(logits.tolist())
        return {key: np.array(values) for key, values in scores.items()}
