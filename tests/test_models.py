"""训练、接缝打分与候选排名的可执行检查。"""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch"), "请安装 ml 可选依赖")
class ModelTests(unittest.TestCase):
    def test_seam_ranking(self):
        from training.benchmark import evaluate

        class EdgeModel:
            models = ("local",)

            def score(self, row, pairs, names):
                pixels = row.astype(float)
                values = [-np.abs(pixels[i, :, -1] - pixels[j, :, 0]).sum() for i, j in pairs]
                return {"local": values}

        rows = np.zeros((1, 19, 180, 72), dtype=np.uint8)
        rows[0, :, :, :8] = np.arange(19)[:, None, None] * 4
        rows[0, :, :, -8:] = np.arange(1, 20)[:, None, None] * 4
        # 每片的右边缘与下一片左边缘一致。相隔一片的候选也在前三。
        aligned = evaluate(rows, EdgeModel())
        blank = evaluate(np.zeros_like(rows), EdgeModel())
        for name in ("visual", "local"):
            self.assertEqual(aligned[name]["top1"], 18)
            self.assertEqual(aligned[name]["detected"], 0)
            self.assertEqual(blank[name]["false_alerts"], 18)
            self.assertEqual(blank[name]["detected"], 17)

    def test_ranking_update(self):
        from shredrestore.models.verifier import Verifier
        from training.train_review import candidate_batch
        import torch

        torch.manual_seed(42)
        model = Verifier()
        before = model.head.attention.in_proj_weight.detach().clone()
        right, choices = candidate_batch(torch.rand(4, 60, 1024), size=6)
        scores = model(right.repeat_interleave(4, 0), choices.flatten(0, 1)).reshape(-1, 4)
        loss = torch.nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(before, model.head.attention.in_proj_weight))

    def test_pair_scoring(self):
        from shredrestore.models import CrossAttentionScorer
        import torch

        model = CrossAttentionScorer(dim=16, heads=2)
        scores = model(torch.rand(3, 6, 16), torch.rand(3, 4, 16), "right")
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(torch.isfinite(scores).all())
