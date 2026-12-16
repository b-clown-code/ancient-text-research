# Ancient Text Research

I train small language models to translate Akkadian, Ancient Greek, Egyptian,
Latin, Old English and Old Norse. I study what changes when I give a model
different texts, train it longer, or change how it chooses a translation.

[Translation studies](TRANSLATION.md) · [Earlier research](RESULTS.md) · [Run the CPU examples](SETUP.md)

## Can a translator catch its own repetitions?

On 534 English-to-Old-Norse passages, my K2 model often got stuck repeating
itself. I kept the weights fixed and changed one decision. Instead of taking
the most likely token at every step, I sampled 16 translations and picked the
one that agreed most closely with the others. The selector never saw the
reference translation.

![Repetition flags on 534 English-to-Old-Norse passages fell from 165 with greedy decoding to 1 with consensus decoding.](docs/decoding.svg)

Agreement with the reference translations improved too, from **29.93 to
33.48 chrF2**. The tradeoff was generating 16 candidates per passage.
And 170 selected outputs still reached the length limit, so a low repetition
count alone tells us little about completeness. [See the four Germanic directions](TRANSLATION.md#old-english-and-old-norse).

## Selected test results

Each row compares the same passages in the same direction. **chrF2** measures
character overlap with a reference translation. Higher scores indicate closer
wording, but even a high score can miss a change in meaning.

| Direction | Passages | Before | After | What changed |
|---|---:|---:|---:|---|
| [Akkadian → English](TRANSLATION.md#akkadian) | 366 | 53.83 | **56.27** | Greedy → consensus decoding |
| [English → Akkadian](TRANSLATION.md#akkadian) | 366 | 47.92 | **49.68** | Greedy → consensus decoding |
| [English → Old Norse](TRANSLATION.md#old-english-and-old-norse) | 534 | 29.93 | **33.48** | Greedy → consensus decoding |
| [Latin → English](TRANSLATION.md#latin-and-ancient-greek) | 200 | 34.04 | **37.74** | More classical Latin pairs |
| [English → Latin](TRANSLATION.md#latin-and-ancient-greek) | 200 | 25.03 | **29.54** | More classical Latin pairs |

Some of the most useful results were failures. The [Egyptian–German model](TRANSLATION.md#egyptian-and-german)
exceeded my threshold for verbatim overlap with training text. In [Akkadian](TRANSLATION.md#what-changed-during-training),
rewarding more predictable language reduced translation quality.

[Read the full study](TRANSLATION.md) · [What I’m testing next](TRANSLATION.md#future-work)

## Code you can run

The translation studies publish aggregate results. The code here covers my
earlier work on retrieval and language-model training. All three examples run
on CPU with generated inputs after [setup](SETUP.md).

| Example | What it exercises |
|---|---|
| [Passage retrieval](examples/retrieval_synthetic.py) | Search a small SQLite index and return a passage with a citation |
| [Transformer training](examples/cpu_transformer_step.py) | Fit a byte-level tokenizer and run one optimizer step |
| [Mixed precision](examples/cpu_fp32_autocast_step.py) | Train for ten steps with FP32 weights and BF16 autocast |

The [earlier experiments](RESULTS.md) include hybrid retrieval, progressive
layer growth, CUDA and ROCm benchmarks, and the validation audit that changed
how I interpret the training curves.

## Reuse

The [Apache-2.0 license](LICENSE) covers original Python code in `examples/`,
`pretrain/`, `rag_pilot/`, `tests/` and `tools/`. Documentation, figures and
configurations are outside that license. The repository contains no corpus,
benchmark answers, model weights or fitted tokenizers. Reproducing the full
experiments requires separate access to those materials.

[Third-party notices](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff)
