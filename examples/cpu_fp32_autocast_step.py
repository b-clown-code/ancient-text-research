"""Run a few FP32-weight / BF16-autocast training steps on synthetic tokens (CPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pretrain import train_v2  # noqa: E402
from pretrain.model import ModelConfig, parameter_count  # noqa: E402


def main() -> None:
    torch.set_num_threads(1)
    config = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                         ffn_dim=64, max_seq_len=16, activation_checkpointing=False)
    tokens = np.tile(np.arange(8, dtype=np.int32) * 7 % 64, 256)
    model, optimizer, losses = train_v2.train(
        config, tokens, steps=10, batch_size=4, seq_len=16, lr=3e-3, seed=7, warmup_steps=2)
    train_v2.require_fp32(model, optimizer)
    print(json.dumps({
        "device": "cpu",
        "parameters": parameter_count(config),
        "precision": train_v2.PRECISION,
        "param_dtype": str(next(model.parameters()).dtype),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
    }, indent=2))


if __name__ == "__main__":
    main()
