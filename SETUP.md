# Setup and synthetic examples

## Requirements

- Python 3.10 or newer.
- SQLite built with FTS5 (the retrieval example checks this at database setup).
- `numpy` for retrieval internals.
- `torch` and `tokenizers` for the CPU Transformer example.

From the repository root, install the focused demo dependencies into a virtual
environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy torch tokenizers==0.23.2
```

The included catalog fixtures exercise the standalone classification and
metadata parsers using Python's standard library. Full catalog assembly and raw
freeze commands also expect the workspace-only curation runtime and inventory
artifacts, which are deliberately omitted; those end-to-end commands are not a
reproduction path in this portfolio snapshot. Dense neural
retrieval additionally needs `transformers` and either `sentence-transformers`
or a compatible local Transformers model; model files are intentionally not
included. When loading a remote model, provide its immutable Hub commit with
`--revision`; that revision is passed to the tokenizer and model loaders and is
part of the index compatibility identity. Custom model Python is disabled by
default; `--trust-remote-code` explicitly opts in. Dense queries must use the
same model revision, weights, pooling, and embedding dimension as the index.
Older indexes without an encoder identity need to be rebuilt before dense
retrieval. GPU training requires a separately installed PyTorch build compatible
with the chosen CUDA or ROCm system. The CPU examples below do not need a model
download or GPU.

## Synthetic lexical retrieval

Run:

```bash
python examples/retrieval_synthetic.py
```

The example creates a temporary SQLite FTS5 index from two generated passages,
calls the repository's `rag_pilot.system.search_unified()` lexical path, then
formats the retrieved evidence with `rag_pilot.generate.build_rag_prompt()`.
It asserts that the river passage ranks for a synthetic query and prints its
passage citation context. This exercises the included retrieval and citation
formatting implementation; the zero-filled vectors are unused in lexical mode.
It is not a dense-retrieval or corpus-quality evaluation.

## One CPU Transformer step

Run:

```bash
python examples/cpu_transformer_step.py
```

The example fits a tiny byte-level BPE tokenizer from generated English fixture
sentences, constructs the included `pretrain.model.AncientDecoder` with a small
configuration, shifts the token sequence into inputs and targets, and performs
one forward/backward/AdamW update on CPU. It prints the parameter count and loss.
This uses the same model forward/loss implementation as the trainer, with a
small architecture to keep the demo quick.

`pretrain/train.py` trains in pure BF16, which later testing found worse than FP32 weights with BF16 autocast (see [RESULTS.md](RESULTS.md)); it is kept unchanged as the historical trainer.

The full `pretrain.train` entry point streams approved corpus shards and validates
per language; it cannot run on synthetic text without adding a data-source
interface to that trainer. No such refactor is included. The direct model-step
demo exercises the genuine model implementation, but does not claim to validate
the full streaming trainer, checkpoint/resume behavior, or progressive-growth
schedule. Curriculum sampling is available only when an external JSON is
provided explicitly with `--sampling-mode curriculum --curriculum-config PATH`;
no curriculum schedule is included in this snapshot.

## FP32-weight training with BF16 autocast

`pretrain/train_v2.py` is a compact trainer that follows the precision policy
the later private runs used: trainable parameters and AdamW state are FP32
(checked at setup and enforced on resume, which refuses non-FP32 checkpoints),
and the forward pass and loss run under `torch.autocast(dtype=torch.bfloat16)`
on the training device, CPU included, with no GradScaler. Batches are sampled
from a 1-D integer `.npy` token file as a pure function of (seed, step), so the
same inputs reproduce the batch sequence on resume. Use the same token array,
seed, model settings and learning-rate schedule when resuming. The trainer
does not check these for changes. Exact agreement was tested on CPU only. It was written for this repository
and is not the private trainer that produced the results in
[RESULTS.md](RESULTS.md); its optimizer settings (AdamW betas 0.9/0.95, linear
warmup, cosine decay to 10% of the peak rate, gradient clipping at 1.0) are
reasonable defaults, not the private runs' recipe.

```bash
python examples/cpu_fp32_autocast_step.py
python -m pretrain.train_v2 --tokens TOKENS.npy --config CONFIG.json \
  --checkpoint out.pt --steps N --batch-size B --seq-len L --lr LR
```

`CONFIG.json` holds `pretrain.model.ModelConfig` fields. The example runs ten
steps of a tiny model on synthetic tokens and prints the first and last loss.
`tests/test_train_v2.py` checks the FP32 state, the BF16 autocast forward,
bitwise determinism, and checkpoint resume on CPU.

## Local checks

Run from the repository root in the environment above. The tokenizer version
is pinned because the examples import the BPE trainer from `tokenizers.trainers`.

```bash
export HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python -m unittest discover -s tools -p 'test_catalog_corpus.py' -v
python -m unittest discover -s tests -v
```

These checks use CPU fixtures for cataloging, retrieval, tokenization,
training and checkpoint recovery. They do not reproduce the translation
benchmarks or require a pretrained model.

Dense vector caching is optional and caller-owned. Reads inside an active
transaction bypass and clear the cache so rolled-back vectors cannot persist.
Call `VectorMatrixCache.clear()` when its owner is finished.
