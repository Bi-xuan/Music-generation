import unittest

import numpy as np
import torch

from generate import sample
from model import WaveNet
from prepare import encode, decode
from train import draw_batch, loss, windows


class WaveNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randint(256, (2, 100))

    def test_shifted_targets(self):
        track = np.arange(120, dtype=np.uint8)
        x, y = windows(track, [0, 5], 64)
        self.assertTrue(torch.equal(x + 1, y))
        x, y = draw_batch([track, track + 120], np.random.default_rng(1), 8, 64)
        self.assertTrue(torch.equal(x + 1, y))

    def test_causal_prefix(self):
        changed = self.x.clone()
        changed[:, 70:] = (changed[:, 70:] + 128) % 256
        for att in (False, True):
            model = WaveNet(att)
            pred = model(self.x)
            self.assertEqual(pred.shape, (2, 100, 256))
            self.assertTrue(torch.equal(pred[:, :70], model(changed)[:, :70]))

    def test_attention_reaches_output_and_receives_gradients(self):
        model = WaveNet(True)
        self.assertFalse(torch.allclose(model(self.x), model(self.x, bypass=True)))
        loss(model, self.x[:, :-1], self.x[:, 1:]).backward()
        for p in model.attention.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)
        for grad in model.attention.qkv.weight.grad.chunk(3):
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_longer_context_via_attention(self):
        changed = self.x.clone()
        changed[:, :36] = (changed[:, :36] + 20) % 256
        model = WaveNet(True)
        self.assertTrue(torch.equal(model(self.x, bypass=True)[:, -1],
                                    model(changed, bypass=True)[:, -1]))
        self.assertFalse(torch.allclose(model(self.x)[:, -1], model(changed)[:, -1]))

    def test_paired_initialization(self):
        torch.manual_seed(7)
        base = WaveNet(False)
        torch.manual_seed(7)
        attention = WaveNet(True)
        self.assertTrue(torch.equal(base(self.x), attention(self.x, bypass=True)))

    def test_codec_and_sampling(self):
        codes = np.arange(256)
        np.testing.assert_array_equal(encode(decode(codes)), codes)
        model = WaveNet(True)
        audio = sample(model, 16, 11, 1.)
        self.assertEqual(audio.shape, (16,))
        self.assertLessEqual(np.abs(audio).max(), 1.)
        np.testing.assert_array_equal(audio, sample(model, 16, 11, 1.))


if __name__ == "__main__":
    unittest.main()
