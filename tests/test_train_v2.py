from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pretrain import train_v2  # noqa: E402
from pretrain.model import ModelConfig  # noqa: E402

torch.set_num_threads(4)


def tiny_config():
    return ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                       ffn_dim=64, max_seq_len=16, activation_checkpointing=False)


def synthetic_tokens(n=2048, vocab=64):
    # Repeating pattern so the loss is learnable.
    return np.tile(np.arange(8, dtype=np.int32) * 7 % vocab, n // 8)


def run(steps, **kw):
    return train_v2.train(tiny_config(), synthetic_tokens(), steps=steps, batch_size=4,
                          seq_len=16, lr=3e-3, seed=3, warmup_steps=2, **kw)


class TrainV2Tests(unittest.TestCase):
    def test_state_is_fp32(self):
        model, optimizer = train_v2.build_training(tiny_config(), seed=0, lr=1e-3)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        x = torch.randint(0, 64, (2, 8))
        train_v2.train_step(model, optimizer, x, x, 1e-3)
        states = [v for s in optimizer.state.values() for k, v in s.items() if k != "step"]
        self.assertTrue(states)
        self.assertTrue(all(v.dtype == torch.float32 for v in states))
        train_v2.require_fp32(model, optimizer)

    def test_require_fp32_rejects_bf16(self):
        model, optimizer = train_v2.build_training(tiny_config(), seed=0, lr=1e-3)
        model.to(torch.bfloat16)
        with self.assertRaises(ValueError):
            train_v2.require_fp32(model, optimizer)

    def test_autocast_forward_is_bf16_weights_stay_fp32(self):
        model, _ = train_v2.build_training(tiny_config(), seed=0, lr=1e-3)
        x = torch.randint(0, 64, (2, 8))
        with train_v2.autocast_context("cpu"):
            logits = model(x)["logits"]
        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertEqual(model.embed_tokens.weight.dtype, torch.float32)

    def test_training_is_finite_learns_and_is_deterministic(self):
        model_a, _, losses_a = run(12)
        model_b, _, losses_b = run(12)
        self.assertTrue(all(np.isfinite(losses_a)))
        self.assertLess(np.mean(losses_a[-3:]), np.mean(losses_a[:3]))
        self.assertEqual(losses_a, losses_b)
        for (name, a), (_, b) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)
            self.assertEqual(a.dtype, torch.float32)

    def test_checkpoint_round_trip_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            full, _, _ = run(8)
            run(8, stop_step=4, checkpoint=path)
            resumed, optimizer, losses = run(8, resume=path)
            self.assertEqual(len(losses), 4)
            for (name, a), (_, b) in zip(full.state_dict().items(), resumed.state_dict().items()):
                self.assertTrue(torch.equal(a, b), name)
            train_v2.require_fp32(resumed, optimizer)

    def test_resume_refuses_bf16_checkpoint(self):
        model, optimizer = train_v2.build_training(tiny_config(), seed=0, lr=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            train_v2.save_checkpoint(path, model, optimizer, tiny_config(), step=0, seed=0,
                                     training_config={})
            ckpt = torch.load(path, weights_only=True)
            ckpt["model"] = {k: v.to(torch.bfloat16) for k, v in ckpt["model"].items()}
            torch.save(ckpt, path)
            with self.assertRaises(ValueError):
                train_v2.load_checkpoint(path, model, optimizer)
            ckpt["training_config"]["precision"] = "bf16"
            torch.save(ckpt, path)
            with self.assertRaises(ValueError):
                train_v2.load_checkpoint(path, model, optimizer)

    def test_batches_are_a_function_of_seed_and_step(self):
        t = synthetic_tokens()
        a = train_v2.get_batch(t, 5, seed=1, batch_size=3, seq_len=8)
        b = train_v2.get_batch(t, 5, seed=1, batch_size=3, seq_len=8)
        c = train_v2.get_batch(t, 6, seed=1, batch_size=3, seq_len=8)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[0], c[0]))
        self.assertTrue(torch.equal(a[0][:, 1:], a[1][:, :-1]))

    def test_lr_schedule(self):
        self.assertAlmostEqual(train_v2.lr_at(0, 1.0, 4, 20), 0.25)
        self.assertAlmostEqual(train_v2.lr_at(4, 1.0, 4, 20), 1.0)
        self.assertAlmostEqual(train_v2.lr_at(20, 1.0, 4, 20), 0.1)


if __name__ == "__main__":
    unittest.main()
