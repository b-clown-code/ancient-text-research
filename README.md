# Ancient Text Research

I train small language models to translate Akkadian, Ancient Greek, Egyptian,
Latin, Old English and Old Norse, and study how recurrent byte-level language
models (`Forge Mini` at 165M and `Forge V12` at 775M) read, copy, use tools,
and construct relational circuits across internal loops.

[Translation & local generation (Dec 28)](TRANSLATION.md) · [Experiments, Forge Mini & Forge V12 (Dec 28)](RESULTS.md) · [Run the CPU examples](SETUP.md)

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

## Selected translation results (through 28 December 2026)

Each row compares the same passages in the same direction. **chrF2** measures
character overlap with a reference translation. Higher scores indicate closer
wording, but even a high score can miss a change in meaning.

| Direction | Passages | Before / baseline | After / comparator | What changed |
|---|---:|---:|---:|---|
| [Akkadian → English](TRANSLATION.md#akkadian) | 366 | 53.83 (`K2 E6c` greedy) | **56.10** (`E8` 4-beam) / **56.27** (`E6c MBR-16`) / **64.94** (`ATF B2c`) | Consensus decoding, `MiniCPM5 E8` step 8,139 4-beam, & corrected `ATF B2c` match |
| [English → Akkadian](TRANSLATION.md#per-direction-qualification-minicpm5-e8-step-8139-vs-k2-e6c-and-atf-b2c) | 366 | 47.92 (`K2 E6c` greedy) | **49.68** (`E6c MBR-16`) vs **31.67** (`E8` 4-beam) | 1.08B `E6c` leads 2.52B `E8` (`<1` ep) by >15 pts → per-direction qualification |
| [English → Old Norse](TRANSLATION.md#old-english-and-old-norse) | 534 | 29.93 | **33.48** | Greedy → consensus decoding (`K2`) |
| [Latin → English](TRANSLATION.md#latin-and-ancient-greek) | 200 | 34.04 (`E7 v1`) | 37.74 (`v2`) / **40.96** (`v3 P0c`) | More classical Latin pairs; `P0c` passed memorization (`0.717%`) |
| [English → Latin](TRANSLATION.md#latin-and-ancient-greek) | 200 | 25.03 (`E7 v1`) | 29.54 (`v2`) / **33.33** (`v3 P0c`) | More classical Latin pairs (24/200 hit 256-token cap) |
| [English → Latin, matched](TRANSLATION.md#comparing-e7-v3-p0c-qwen-4-35b-a3b-and-opus-latin-specialists) | 25 | 34.75 (`E7 v3 P0c`) | **42.74** (`Qwen 4 35B-A3B IQ3`) | General 35B MoE comparator (`lat→en` 42.85 vs 45.46; `en→grc` 24/25 capped) |
| [Latin ↔ English, dev](TRANSLATION.md#comparing-e7-v3-p0c-qwen-4-35b-a3b-and-opus-latin-specialists) | 120 | 36.28 / 31.49 (shared) | **37.32 / 34.97** (specialists) | Staged OPUS (Marian) Latin specialists (`lat→en` / `en→lat` greedy dev) |

**Audits, negative findings, and R9700 local lesson generation (December 17–28):**
- **Withdrawn empty-candidate comparisons & blind synthetic audit.** On 17
  December I withdrew earlier empty-candidate `ATF` comparisons after
  recovering the native 366-row `ATF B2c` predictions (`64.94` vs `56.27`). A
  blind AI review of the `SD6` synthetic supply pilot judged **0/17 Greek** and
  **0/4 Akkadian** preliminary survivors usable as written (`4/12` `E6c MBR-16`
  and `4/12` `ATF B2c` usable on a 12-item Akkadian sample; `0/12` for `Qwen 4
  IQ3`), keeping Stage 04 and the 27M-word synthetic ancient factory parked
  behind per-direction semantic qualification and a [50% explicit-linguistics CPT rule](TRANSLATION.md#latin-readiness-and-the-50-explicit-linguistics-curriculum-rule).
- **Forensic retrospective & memorization gate.** `E7 v3 P0c` passed the
  Apache-2.0 verbatim overlap gate at **0.717%** (`11/1,534`), whereas
  [Egyptian–German `E9a`](TRANSLATION.md#egyptian-and-german) remains
  quarantined (`88/523` = 16.83%). Replaying `E7 v3`'s 18M-token CPT revealed
  that only 2.83% was grammar/language study, *Lewis & Short* and *LSJ* were
  unopened, Greek used **5.20 vs 2.32 tokens/word** (2.24× Latin), and a
  256-token cap truncated 55/200 `en→grc` test outputs. On [short conversational Latin utterances](TRANSLATION.md#comparing-e7-v3-p0c-qwen-4-35b-a3b-and-opus-latin-specialists),
  local `Qwen 4 Q4` reached **0.939** (`en→lat`) and **0.982** (`lat→en`)
  reference similarity at **~1.2 s** median latency while preserving role
  reversal and negation.
- **High-throughput local lesson generation on an R9700 (Dec 21–23).** To build
  source-grounded reading and grammar exercises without inventing ancient prose,
  every generated lesson had to quote an attested passage verbatim and pass
  13-gram decontamination checks (with hidden chain-of-thought turned off). On a
  single 32 GB R9700, moving from Vulkan `llama-server` (210.2 decode tok/s on
  Gemma 4 26B-A4B; 162.8 tok/s on Qwen 4 35B-A3B at concurrency 8) and ROCm
  `vllm-radiance` (230.1 tok/s on Qwen 3.8 27B) to a standalone C++20/HIP
  `Radiance` runtime with 3-token speculative decoding raised throughput on Qwen
  4 35B-A3B to **1,012.5 decode tok/s and 1.76M accepted answer words/GPU-hour**
  at concurrency 32 and 218 W ([full runtime comparison](TRANSLATION.md#local-source-grounded-educational-generation-on-r9700-december-21-to-23)).

[Read the full translation & local-generation study](TRANSLATION.md) · [What I’m testing next](TRANSLATION.md#future-work)

## Recurrent byte-level models: `Forge Mini` (165M) and `Forge V12` (775M)

Alongside translation, I study how recurrent byte-level language models—which
process raw UTF-8 bytes grouped into short patches and cycle through shared
middle layers multiple times per token—copy text, call tools, and build
internal representations:

- **Pre-300 CE supply, B1 audit, and copying mechanisms (`Forge Mini` 165M, Dec 19–20).**
  Structural recovery across TEI drama, verse, letters, and inscriptions brought
  dated pre-300 CE candidates to **255.37 MB** (33.95 MB Latin + 221.41 MB
  Greek; complete Terence exchanges rose from **4 to 688 of 795**). A byte-exact
  audit also caught **3.52%** (1.78 MB) of the earlier frozen `B1` Latin cache
  coming from three misrouted post-300 Gutenberg books, so classical-only claims
  for `B1` are withdrawn. Mechanistic ablations on `B1` isolated its 4-/6-byte
  induction head as a 4-letter copying relay (**36/88 → 88/88** once four
  starting letters were supplied), exposed a `<8`-byte final-patch boundary
  blind spot, and showed via activation swaps that looped prelude reinjection
  actively recovers early context across passes (**115/118** pairs flipped).
- **Latin tool calling and a cross-scale copy bottleneck (Dec 21–24).**
  Trained strictly on Latin and Greek (0 English documents, 35% authentic
  Latin/Greek reading replay), `Forge Mini` learned to chain structured Latin
  tool calls (`lege → computa → emenda → exsequere`), reaching **93.8%** valid
  tool syntax and tool choice while preserving reading loss across **12 of 13**
  genres (−0.0077 Latin and −0.0011 Greek BPC; 1/32 greedy repeats). Exact
  argument copying stalled at **43.8%**, and a distance-controlled probe across
  20 to 180 intervening bytes showed why: `165M` `Forge Mini` scored **0/8** once
  an unfamiliar argument fell outside its local decoder window, whereas `775M`
  `Forge V12` scored a flat **7/8 (87.5%)** out to 180+ bytes.
- **What next-byte pretraining omits, and how byte-patch alignment fixes it (`Forge V12` 775M, Dec 25–28).**
  Across five `Forge V12` pretraining checkpoints from 0.40 to 20.97 GB of
  FineWeb-Edu (held-out loss `1.2772 → 1.0618` BPB at 4 loops; 4-gram loops
  `70.0% → 0.0%`), linear probes over 50 counterfactual families hit **100%**
  from Loop 1 on individual number magnitude, active/passive roles, negation,
  and grammatical number—yet pairwise number comparison stayed near chance
  (**54.0%**), and 40 MB of extra FineWeb continued pretraining moved it **0.0
  percentage points** (1/10 held-out reasoning gates). Inspecting early
  fine-tuning errors showed that whitespace patching grouped multi-digit numbers
  (`160`) into single patches that hid place value. Formatting worked steps as
  space-separated single digits (`1 6 0`, 30 MB exposure with 710.7M memory and
  routed-expert parameters frozen) lifted the internal linear comparison probe
  by **+33.0 points (`54.0% → 87.0%`)**, raised unseen multi-digit carry
  addition from **5.0% to 70.0%**, and passed **8 of 10** held-out reasoning
  gates (FineWeb retention 1.0916 BPB):

![Forge V12 post-Coda comparative_quantity linear probe accuracy and sealed MVI gates passed across Raw 20.97 GB, +40 MB FineWeb CPT, v6 (30 MB), and v7 Atomic-Digit (30 MB).](docs/loop_probes_v12.svg)

[Read the Stage-I diagnostics (Dec 19–20)](RESULTS.md#pre-300-ce-roman-foundation-and-forge-mini-stage-i-diagnostics-2026-12-19-to-2026-12-20) · [Read Wave 1 `<actus>` & Forge V12 loop/SFT results (Dec 21–28)](RESULTS.md#pure-ancient-wave-1-tool-use-forge-v12-loop-emergence-and-e08-atomic-digit-sft-2026-12-21-to-2026-12-28)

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
