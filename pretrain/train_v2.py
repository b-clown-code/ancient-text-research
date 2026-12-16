"""FP32-weight causal-LM trainer with BF16 autocast.

``pretrain/train.py`` is kept unchanged as the historical trainer; it holds weights and AdamW
state in pure BF16, which was later found to be materially worse. This module is the
compact public counterpart of the later recipe:

- trainable parameters and AdamW state are FP32 (checked, and enforced on resume)
- forward and loss run under ``torch.autocast(dtype=torch.bfloat16)`` on the training device,
  CPU included, so the CPU path exercises the same numerics policy as a GPU run
- no GradScaler (BF16 has FP32's exponent range)
- batches come from a flat token array and are a pure function of (seed, step), so the same token
  array and training settings reproduce the batch sequence on resume

It reads a 1-D integer ``.npy`` token file; there are no bundled corpora or default paths.
No DataLoader is used.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .model import AncientDecoder, ModelConfig, parameter_count

PRECISION = "fp32-autocast"
TRAIN_DTYPE = torch.float32
AUTOCAST_DTYPE = torch.bfloat16


def autocast_context(device_type):
    return torch.autocast(device_type, dtype=AUTOCAST_DTYPE)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _non_fp32(tensors):
    return sorted({str(t.dtype) for t in tensors
                   if torch.is_tensor(t) and t.is_floating_point() and t.dtype != TRAIN_DTYPE})


def require_fp32(model, optimizer):
    """Raise unless every parameter and every floating optimizer-state tensor is FP32."""
    bad = _non_fp32(p for p in model.parameters())
    bad += _non_fp32(v for state in optimizer.state.values() for k, v in state.items()
                     if k != "step")
    if bad:
        raise ValueError(f"non-FP32 floating training state: {sorted(set(bad))}")


def build_training(config, *, seed, lr, weight_decay=0.1, device="cpu"):
    """Create an FP32 model and AdamW optimizer on ``device``."""
    seed_everything(seed)
    model = AncientDecoder(config).to(device=device, dtype=TRAIN_DTYPE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                  betas=(0.9, 0.95))
    require_fp32(model, optimizer)
    return model, optimizer


def lr_at(step, base_lr, warmup_steps, total_steps, min_ratio=0.1):
    """Linear warmup then half-cosine decay to ``min_ratio * base_lr``; ``step`` is 0-based."""
    if warmup_steps and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    span = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / span))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def load_tokens(path):
    tokens = np.load(path, mmap_mode="r")
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("token file must be a 1-D integer .npy array")
    return tokens


def get_batch(tokens, step, *, seed, batch_size, seq_len):
    """Deterministic (x, y) batch for ``step``; windows are sampled uniformly with replacement."""
    if len(tokens) < seq_len + 1:
        raise ValueError("token array shorter than seq_len + 1")
    rng = np.random.default_rng([seed, step])
    starts = rng.integers(0, len(tokens) - seq_len, size=batch_size)
    rows = np.stack([np.asarray(tokens[s:s + seq_len + 1], dtype=np.int64) for s in starts])
    batch = torch.from_numpy(rows)
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


def train_step(model, optimizer, x, y, lr, *, grad_clip=1.0):
    """One optimizer step. Forward/loss under BF16 autocast; backward and update in FP32."""
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(x.device.type):
        loss = model(x, labels=y)["loss"]
    loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach())


def save_checkpoint(path, model, optimizer, config, *, step, seed, training_config):
    path = Path(path)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "config": config.__dict__.copy(), "step": step, "seed": seed,
               "training_config": {**training_config, "precision": PRECISION}}
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(path, model, optimizer, device="cpu"):
    """Restore state in place and return the checkpoint dict. Refuses non-FP32 checkpoints."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if (ckpt.get("training_config") or {}).get("precision") != PRECISION:
        raise ValueError(f"checkpoint was not trained with {PRECISION}; "
                         "BF16 rounding cannot be undone by casting")
    bad = _non_fp32(ckpt["model"].values())
    bad += _non_fp32(v for s in ckpt["optimizer"]["state"].values() for k, v in s.items()
                     if k != "step")
    if bad:
        raise ValueError(f"checkpoint has non-FP32 floating state: {sorted(set(bad))}")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    require_fp32(model, optimizer)
    return ckpt


def train(config, tokens, *, steps, batch_size, seq_len, lr, seed=0, warmup_steps=0,
          weight_decay=0.1, grad_clip=1.0, device="cpu", resume=None, checkpoint=None,
          save_every=0, stop_step=None, log=None):
    """Run (or resume) training up to ``steps`` total steps (or ``stop_step``, which ends
    early with the same LR schedule and saves a resumable checkpoint); return (model, optimizer, losses)."""
    model, optimizer = build_training(config, seed=seed, lr=lr,
                                      weight_decay=weight_decay, device=device)
    training_config = {"steps": steps, "batch_size": batch_size, "seq_len": seq_len,
                       "lr": lr, "warmup_steps": warmup_steps,
                       "weight_decay": weight_decay, "grad_clip": grad_clip}
    start = 0
    if resume:
        start = int(load_checkpoint(resume, model, optimizer, device)["step"])
    losses = []
    end = steps if stop_step is None else min(steps, stop_step)
    for step in range(start, end):
        x, y = get_batch(tokens, step, seed=seed, batch_size=batch_size, seq_len=seq_len)
        loss = train_step(model, optimizer, x.to(device), y.to(device),
                          lr_at(step, lr, warmup_steps, steps), grad_clip=grad_clip)
        losses.append(loss)
        if log:
            log({"step": step + 1, "loss": loss})
        done = step + 1
        if checkpoint and (done == end or (save_every and done % save_every == 0)):
            save_checkpoint(checkpoint, model, optimizer, config, step=done, seed=seed,
                            training_config=training_config)
    return model, optimizer, losses


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tokens", required=True, type=Path, help="1-D integer .npy token ids")
    p.add_argument("--config", required=True, type=Path, help="ModelConfig JSON")
    p.add_argument("--checkpoint", required=True, type=Path, help="checkpoint output path")
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--batch-size", required=True, type=int)
    p.add_argument("--seq-len", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    config = ModelConfig(**json.loads(args.config.read_text()))
    print(json.dumps({"parameters": parameter_count(config), "precision": PRECISION}))
    train(config, load_tokens(args.tokens), steps=args.steps, batch_size=args.batch_size,
          seq_len=args.seq_len, lr=args.lr, seed=args.seed, warmup_steps=args.warmup_steps,
          weight_decay=args.weight_decay, grad_clip=args.grad_clip, device=args.device,
          resume=args.resume, checkpoint=args.checkpoint, save_every=args.save_every,
          log=lambda row: print(json.dumps(row)))


if __name__ == "__main__":
    main()
