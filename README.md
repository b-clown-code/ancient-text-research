# Ancient Text Research

I train small language models to translate Akkadian, Ancient Greek, Egyptian,
Latin, Old English and Old Norse, and study how compact byte-level ancient
foundation models read, copy, and retrieve information across recurrent loops.

[Translation studies (Dec 20)](TRANSLATION.md) · [Experiments & Forge Mini (Dec 20)](RESULTS.md) · [Run the CPU examples](SETUP.md)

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

## Selected translation results (through 20 December 2026)

Each row compares the same passages in the same direction. **chrF2** measures
character overlap with a reference translation. Higher scores indicate closer
wording, but even a high score can miss a change in meaning.

| Direction | Passages | Before / baseline | After / comparator | What changed |
|---|---:|---:|---:|---|
| [Akkadian → English](TRANSLATION.md#akkadian) | 366 | 53.83 (`K2 E6c` greedy) | **56.27** (`MBR-16`) / **64.94** (`ATF B2c` 4-beam) | Consensus decoding; Dec 17 corrected `ATF B2c` match (+6.53 to +10.92 CI) |
| [English → Akkadian](TRANSLATION.md#akkadian) | 366 | 47.92 | **49.68** | Greedy → consensus decoding (`K2 E6c`) |
| [English → Old Norse](TRANSLATION.md#old-english-and-old-norse) | 534 | 29.93 | **33.48** | Greedy → consensus decoding (`K2`) |
| [Latin → English](TRANSLATION.md#latin-and-ancient-greek) | 200 | 34.04 (`E7 v1`) | 37.74 (`v2`) / **40.96** (`v3 P0c`) | More classical Latin pairs; `P0c` passed memorization (`0.717%`) |
| [English → Latin](TRANSLATION.md#latin-and-ancient-greek) | 200 | 25.03 (`E7 v1`) | 29.54 (`v2`) / **33.33** (`v3 P0c`) | More classical Latin pairs (24/200 hit 256-token cap) |
| [English → Latin, matched](TRANSLATION.md#comparing-e7-v3-p0c-qwen-4-35b-a3b-and-opus-latin-specialists) | 25 | 34.75 (`E7 v3 P0c`) | **42.74** (`Qwen 4 35B-A3B IQ3`) | General 35B MoE comparator (`lat→en` 42.85 vs 45.46; `en→grc` 24/25 capped) |
| [Latin ↔ English, dev](TRANSLATION.md#comparing-e7-v3-p0c-qwen-4-35b-a3b-and-opus-latin-specialists) | 120 | 36.28 / 31.49 (shared) | **37.32 / 34.97** (specialists) | Staged OPUS (Marian) Latin specialists (`lat→en` / `en→lat` greedy dev) |

**Audits and negative findings drove the December 17–20 decisions:**
- **Withdrawn empty-candidate comparisons & blind synthetic audit.** On 17
  December I withdrew earlier empty-candidate `ATF` comparisons after
  recovering the native 366-row `ATF B2c` predictions (`64.94` vs `56.27`). A
  blind AI review of the `SD6` synthetic supply pilot judged **0/17 Greek** and
  **0/4 Akkadian** preliminary survivors usable as written (`4/12` `E6c MBR-16`
  and `4/12` `ATF B2c` usable on a 12-item Akkadian sample; `0/12` for `Qwen 4
  IQ3`), keeping synthetic production on hold.
- **Forensic retrospective & memorization gate.** `E7 v3 P0c` passed the
  Apache-2.0 verbatim overlap gate at **0.717%** (`11/1,534`), whereas
  [Egyptian–German `E9a`](TRANSLATION.md#egyptian-and-german) remains
  quarantined (`88/523` = 16.83%). Replaying `E7 v3`'s 18M-token CPT revealed
  that only 2.83% was grammar/language study, *Lewis & Short* and *LSJ* were
  unopened, Greek used **5.20 vs 2.32 tokens/word** (2.24× Latin), and a
  256-token cap truncated 55/200 `en→grc` test outputs.
- **Short-utterance interpreter check (Dec 20).** On 8 controlled short Latin
  utterances per direction, local `Qwen 4 Q4` reached **0.939** (`en→lat`) and
  **0.982** (`lat→en`) reference similarity at **~1.2 s** median latency while
  preserving role reversal and negation (versus 0.774 / 0.675 for a dictionary
  gloss).

[Read the full translation study](TRANSLATION.md) · [What I’m testing next](TRANSLATION.md#future-work)

## Pre-300 CE Roman foundation and `Forge Mini` (165M)

In parallel with translation, I audited pre-300 CE Latin and Greek supply and
ran Stage-I mechanistic diagnostics on `Forge Mini` (a 165.4M-parameter
Looped-MoE Byte Hourglass with 4 recurrent loops and 8-byte patches):

- **Pre-300 CE supply & honest B1 audit.** Structural recovery raised dated
  pre-300 CE core candidates to **255.37 MB** (`33.95 MB` Latin + `221.41 MB`
  Greek), lifting complete Terence exchanges from **4 to 688 of 795**, and
  produced a clean **10 MB** V4 balanced sample. A byte-exact audit of the
  earlier frozen `B1` Latin cache found **3.52%** (`1.78 MB`) came from three
  misrouted post-300 Gutenberg books, so any verified classical-only claim for
  B1 is withdrawn.
- **Binding vs brittleness.** On fixed templates, Stage-I training reached
  **469/576 (81.4%)** on unseen animal pairings (0/576 on B1), but broke on
  rephrasing and new nouns (**0/336** correct replacement names; 0/144 complete
  groups) and degraded Latin reading across all 8 genre checks.
- **Copying relay, patch blind spot, and looped reinjection.** Inference-time
  ablation isolated `DynamicInductionFusion(4, 6)` as a 4-letter copying relay
  (**36/88 → 88/88** at 4 supplied letters; **96/96 → 0/96** when disabled on
  cued prompts). Structural probes exposed an **Hourglass `<8`-byte final-patch
  blind spot**, and an 8-way factorial activation swap proved that looped
  reinjection actively recovers early prelude impressions (**115/118** pairs
  flipped after Loop 1 when swapping question + reinjected `h0`, vs **0/118**
  swapping the question patch alone).

[Read the full Stage-I and foundation results](RESULTS.md#pre-300-ce-roman-foundation-and-forge-mini-stage-i-diagnostics-2026-12-19-to-2026-12-20)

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
