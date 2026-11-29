import unittest

import torch
from torch import nn

from qwen_drive_world_model.object_latent_motion import ObjectBoxAutoencoder
from qwen_drive_world_model.transformer_latent_motion import TransformerConfig, TransformerLatentPredictor


class TransformerLatentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.model = TransformerLatentPredictor(TransformerConfig(width=32, layers=2, dropout=0.)).eval()
        # Nonzero output weights make attention and masking observable at initialization.
        nn.init.normal_(self.model.latent_head.weight, std=.1)
        self.history = torch.randn(3, 4, 16)
        self.mask = torch.tensor([[False, False, False, True], [True]*4, [False, True, False, True]])
        self.motion = torch.randn(3, 15)
        self.priors = torch.randn(3, 4, 16)

    def test_future_query_causality(self):
        first, _ = self.model(self.history, self.mask, self.motion, self.priors)
        changed = self.priors.clone()
        changed[:, -1] += 10.
        second, _ = self.model(self.history, self.mask, self.motion, changed)
        torch.testing.assert_close(first[:, :-1], second[:, :-1])
        self.assertGreater((first[:, -1]-second[:, -1]).abs().sum().item(), 0.)
        self.assertEqual(first.shape, (3, 4, 16))

    def test_missing_history_is_ignored_and_gradients_reach_attention(self):
        latent, presence = self.model(self.history, self.mask, self.motion, self.priors)
        changed = self.history.masked_fill(~self.mask[..., None], 1000.)
        second, _ = self.model(changed, self.mask, self.motion, self.priors)
        torch.testing.assert_close(latent, second)
        self.assertTrue(torch.isfinite(latent).all())
        ae = ObjectBoxAutoencoder().requires_grad_(False)
        loss = ae.decoder(latent).square().mean() + presence.square().mean()
        loss.backward()
        gradient = self.model.encoder.layers[0].self_attn.in_proj_weight.grad
        self.assertGreater(gradient.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in ae.parameters()))

    def test_reject_missing_current(self):
        mask = self.mask.clone()
        mask[0, -1] = False
        with self.assertRaises(ValueError):
            self.model(self.history, mask, self.motion, self.priors)


if __name__ == '__main__':
    unittest.main()
