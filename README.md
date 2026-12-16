# Ancient Text Research

An ongoing engineering research prototype for cataloging heterogeneous ancient-text sources, retrieving passages with lexical, dense, and graph signals, training decoder-only language models, and evaluating translation across ancient and historical languages. This repository demonstrates software and ML systems engineering. It does not release a corpus, dataset, tokenizer, or model.

## Translation studies

How much does a translator learn from a larger collection of classical texts?
Across two MiniCPM5 runs, Latin-to-English scores rose from **34.04 to 37.74
chrF2** and English-to-Latin scores rose from **25.03 to 29.54**.
The later model still repeated itself on 60 of 200 English-to-Latin prompts.

The [translation report](TRANSLATION.md) follows the experiments from multilingual
fine-tuning to specialists for Akkadian, Latin, Ancient Greek, Egyptian, Old English
and Old Norse. It separates held-out tests from development results and documents
where training or decoding changes hurt performance.

## Engineering work completed

- Built catalog and raw-inventory utilities around deterministic manifests, checksums, and bounded parsing.
- Implemented hybrid retrieval with SQLite FTS5, dense-vector ranking, reciprocal-rank fusion, graph proximity, citation anchors, and retrieval evaluation.
- Implemented a configurable decoder-only Transformer, byte-level BPE tokenizer interface, data packing, training loop, and identity-preserving progressive depth growth.
- Benchmarked optimizer microbatch choices on CUDA and ROCm, and completed matched fixed-depth/progressive-depth training comparisons through 100M tokens.
- Added an FP32-weights/BF16-autocast trainer alongside the historical pure-BF16 one.
- Wrote evaluation protocols and decision rules before the outputs they govern (preregistered, with post-hoc corrections and exceptions labelled), resumable checksum-pinned scoring, n-gram overlap/duplicate screening between train, validation and replay data, and paired, family-clustered bootstrap intervals.

## System overview

```mermaid
flowchart LR
  A[Source manifests] --> B[Catalog and inventory tools]
  B --> C[Selection and provenance]
  C --> D[Lexical index]
  C --> E[Dense vectors]
  C --> F[Membership graph]
  D --> G[Hybrid retrieval and citation]
  E --> G
  F --> G
  H[Tokenizer and packed streams] --> I[Transformer training]
  I --> J[Fixed or progressive depth]
  G --> K[Aggregate evaluation]
  J --> K
```

## Experimental results

The RAG pilot's reviewed results, the tokenizer/training summary, GPU comparison, and Gate 5 results are summarized in [RESULTS.md](RESULTS.md). These are experimental findings, not established general results. In particular, Gate 5's 100M comparison has one long-horizon seed and 32 validation batches per language; the fixed-depth Egyptian loss regression remains unexplained. **Update (2026-11-08):** later private checks found that pure-BF16 training (used by `pretrain/train.py` and Gate 5) is materially worse than FP32 weights with BF16 autocast, and that validation streams overlapped training data, so absolute losses should not be quoted as generalization. See [RESULTS.md](RESULTS.md#later-findings-that-qualify-the-results-above-2026-11-08). **Update (2026-11-16):** [RESULTS.md](RESULTS.md) now also summarizes, at aggregate level, a family-split data release that cut measured validation/train 8-gram overlap, a 355.6M-parameter run scored on nine languages, supervised-dataset audits, a fine-tuning pilot that improved translation but degraded language-model quality, and a staged forgetting-repair study. Studies still running (a second repair stage, 50M-token continuation pilots, a fused-kernel parity protocol) are listed there as in progress, with no conclusions.

![Gate 5 macro validation loss by tokens](pretrain/GATE5-LOSS-VS-TOKENS.svg)

![Gate 5 macro validation loss by estimated compute](pretrain/GATE5-LOSS-VS-FLOPS.svg)

## Run synthetic demonstrations

See [SETUP.md](SETUP.md) for focused dependencies and CPU-only synthetic examples using the included retrieval and Transformer implementations:

```bash
python examples/retrieval_synthetic.py
python examples/cpu_transformer_step.py
```

The retrieval example runs lexical search and citation formatting. The training example performs one optimizer step with a small configuration of the real model; it does not run the corpus-streaming trainer.

## Limits and current status

This is an ongoing research prototype. Results depend on specific source selection, evaluation samples, hardware, and software versions. The retrieval graph encodes structural membership rather than validated semantic relations. Retrieval benchmark queries and labels, source texts, data exports, checkpoints, fitted tokenizers, embeddings, and databases are intentionally absent. The repository therefore cannot recreate full reported experiments without separately authorized inputs and artifacts.

The later private work used a fixed-depth model trained with FP32 weights and BF16 autocast on family-split data; the progressive-growth comparison has not been rerun under those conditions, so its Gate 5 advantage remains untested there. All later runs are single-seed, several of the smallest languages have very few independent validation families, and the forgetting-repair arms have not yet been scored on the held-out sets. Broader seeds, independent replication, the in-progress studies' outcomes, and stronger retrieval evaluation remain open work.

## Licensing and artifacts

Apache-2.0 applies only to original Python source files under `examples/`, `pretrain/`, `rag_pilot/`, `tests/`, and `tools/`. It does not license other repository files, including research documentation, aggregate-result figures, configurations, or any excluded corpus, dataset, tokenizer/model artifact, benchmark material, or third-party material. Third-party code dependencies and research attribution are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); dependencies retain their own licenses. Any future Hugging Face model or dataset release requires separate artifact-specific rights and licensing review.

See [CITATION.cff](CITATION.cff) for citation metadata.
