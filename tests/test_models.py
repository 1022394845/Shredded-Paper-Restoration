import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "请安装 ml 可选依赖")
class ModelTests(unittest.TestCase):
    def test_directional_training(self):
        from shredrestore.models import EdgeEncoder
        from training.generate_synthetic import cut_grid
        from training.train import train_step
        import torch

        torch.manual_seed(42)
        model = EdgeEncoder()
        before = model.heads["right"].weight.detach().clone()
        grid = cut_grid(torch.rand(64, 64), 2, 2)
        loss = train_step(model, torch.optim.AdamW(model.parameters()), grid)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, model.heads["right"].weight))

    def test_pair_scoring(self):
        from shredrestore.models import CrossAttentionScorer
        import torch

        model = CrossAttentionScorer(dim=16, heads=2)
        scores = model(torch.rand(3, 6, 16), torch.rand(3, 4, 16), "down")
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(torch.isfinite(scores).all())
