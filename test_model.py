import unittest

import torch
from torch.nn import functional as F

from evaluate import dataset
from model import HEADS, VOCAB, WIDTH, Transformer
from train import make_batch


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.model = Transformer()
        self.tokens = make_batch(3, 8)

    def test_repeated_blocks(self):
        self.assertTrue(torch.equal(self.tokens[:, :8], self.tokens[:, 8:]))
        repeat, control = dataset(3, 8, 7)
        self.assertTrue(torch.equal(repeat[:, :8], repeat[:, 15:]))
        self.assertTrue(torch.equal(repeat[:, :15], control[:, :15]))
        self.assertFalse(torch.equal(repeat[:, 15:], control[:, 15:]))

    def test_mask(self):
        logits, patterns = self.model(self.tokens)
        self.assertEqual(logits.shape, (3, 16, VOCAB))
        for weights in patterns:
            self.assertEqual(weights.shape, (3, HEADS, 16, 16))
            self.assertEqual(weights.triu(1).count_nonzero().item(), 0)
            torch.testing.assert_close(weights.sum(-1), torch.ones(3, HEADS, 16))

    def test_future_tokens_cannot_change_predictions(self):
        before, _ = self.model(self.tokens)
        self.tokens[:, 6:] = (self.tokens[:, 6:] + 1) % VOCAB
        after, _ = self.model(self.tokens)
        torch.testing.assert_close(before[:, :6], after[:, :6])

    def test_ablation(self):
        # capture the actual inputs to each output projection
        seen = []
        def capture(module, inputs):
            seen.append(inputs[0].detach().clone())

        for layer in self.model.layers:
            layer.output.register_forward_pre_hook(capture)
        self.model(self.tokens)
        for layer in range(2):
            for head in range(HEADS):
                self.model(self.tokens, ablate=(layer, head))
                expected = seen[layer].clone().view(3, 16, HEADS, WIDTH // HEADS)
                expected[:, :, head] = 0
                torch.testing.assert_close(seen[-2 + layer], expected.flatten(2))

    def test_training_gradients(self):
        logits, _ = self.model(self.tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), self.tokens[:, 1:].flatten())
        loss.backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
