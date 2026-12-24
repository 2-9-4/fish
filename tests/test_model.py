import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fish.model import FishLM, ModelConfig
from fish.train import TrainConfig, TokenStream, lr_schedule, select_loops


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(vocab_size=64, block_size=16, dim=32, n_heads=4,
                               n_prefix=1, n_core=2, n_suffix=1, dropout=0)

    def test_shapes_and_gradients(self):
        model = FishLM(self.cfg)
        x = torch.randint(0, 64, (2, 12))
        logits, loss = model(x, x, loops=3)
        self.assertEqual(logits.shape, (2, 12, 64))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.core[0].fc.weight.grad)
        self.assertIs(model.lm_head.weight, model.token.weight)
        self.assertEqual(model.description(3)["effective_layers"], 8)
        self.assertEqual(model.count_parameters(), model.description(1)["parameters"])

    def test_causality(self):
        model = FishLM(self.cfg).eval()
        a = torch.randint(0, 64, (1, 12))
        b = a.clone()
        b[:, 6:] = torch.randint(0, 64, (1, 6))
        with torch.no_grad():
            pa, _ = model(a, loops=2)
            pb, _ = model(b, loops=2)
        torch.testing.assert_close(pa[:, :6], pb[:, :6], atol=1e-5, rtol=1e-5)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            ModelConfig(dim=33, n_heads=4)
        model = FishLM(self.cfg)
        with self.assertRaises(ValueError):
            model(torch.ones(1, 20, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.ones(1, 2, dtype=torch.long), loops=0)

    def test_lr_and_mixed_loops(self):
        cfg = TrainConfig(steps=20, warmup_steps=4, mixed_loops=True, max_loops=3)
        self.assertAlmostEqual(lr_schedule(cfg, 0), cfg.lr / 4)
        self.assertEqual(select_loops(cfg, 0, random.Random(0)), 1)
        self.assertIn(select_loops(cfg, 20, random.Random(0)), (1, 2, 3))

    def test_split_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.arange(100, dtype=np.uint16).tofile(p / "train.bin")
            np.arange(100, 200, dtype=np.uint16).tofile(p / "val.bin")
            (p / "meta.json").write_text(json.dumps({"vocab_size": 256}))
            stream = TokenStream(p, 8)
            g = torch.Generator().manual_seed(1)
            x, y = stream.sample("val", 2, "cpu", g)
            self.assertTrue((x >= 100).all())
            torch.testing.assert_close(y[:, :-1], x[:, 1:])


if __name__ == "__main__":
    unittest.main()
