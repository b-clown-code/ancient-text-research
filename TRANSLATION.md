# Translation across ancient and historical languages

**Research snapshot · 28 December 2026** · [Project overview](README.md) · [Experiments, Forge Mini & Forge V12](RESULTS.md)

A translator can earn a better score simply because someone excluded its
worst outputs. In my English-to-Latin test, removing 60 repetitive answers
raised the score from 29.54 to 37.86 without changing a single translation.
I keep those answers in the headline scores and track repetition separately.

I used two approaches to improve the translations themselves. One changed the
texts the model learned from. The other kept the model fixed and changed how
it chose among possible answers.

**December 17–28 audits, per-direction qualification, and local lesson generation.**
A forensic recovery on 17 December withdrew earlier internal Akkadian
comparisons against external prior art (`ATF B2c`) that had loaded an empty
candidate file; on the matched native 4-beam outputs (`n = 366`), `ATF B2c`
leads `K2 E6c MBR-16` by 64.94 to 56.27 chrF2, while completed 4-beam scoring
of `MiniCPM5 E8` (step 8,139) reached **56.10** into English yet only **31.67**
into Akkadian—establishing independent **per-direction qualification**. A blind
AI review judged **0/17 Greek** and **0/4 Akkadian** preliminary
synthetic-pipeline survivors usable as written, so Stage 04 admission and the
planned 27M-word synthetic ancient factory remain gated behind per-direction
semantic checks and a 50% explicit-linguistics curriculum rule. In parallel
(December 21–23), source-grounded English educational generation anchored to
verbatim classical quotes scaled on a single 32 GB R9700 to **1,012.5 decode
tokens/s** and **1,764,467 accepted answer words/GPU-hour** (`8,105` words/Wh
at `C = 32` and `218 W`) using standalone C++20/HIP `Radiance` with zero
invented ancient prose.

[Latin and Greek](#latin-and-ancient-greek) · [Akkadian](#akkadian) ·
[Synthetic audit](#synthetic-data-screening-audit-december-17) ·
[Egyptian](#egyptian-and-german) · [Germanic](#old-english-and-old-norse) ·
[Earlier models](#earlier-multilingual-models) ·
[Local generation](#local-source-grounded-educational-generation-on-r9700-december-21-to-23) ·
[Sources](#sources-and-limits)

## How I evaluated the models

- **chrF2** measures character n-gram overlap with a reference translation,
  weighting recall more heavily than precision. Higher is better. A score of
  40 does not mean 40% of passages are correct. Compare models on the same
  passages and direction. Spelling conventions and legitimate alternative
  translations affect the score.
- **Test** denotes held-out examples. Some test sets were reused across model
  iterations, so the comparisons are exploratory. **Development** scores guided
  checkpoint or decoder selection. Tables include repetitive outputs unless
  specifically marked.
- A parallel pair can supply two training examples by reversing the direction.
  Counts of pairs below count the underlying alignment once. Most specialists
  trained small sets of additional weights (low-rank adapters, or LoRA)
  while keeping the underlying model frozen. I used K2-Horizon-0.9B (1.08B stored parameters)
  or MiniCPM5-2B (2.52B). Some runs first continued language-model pretraining
  on domain texts, then used supervised fine-tuning on translations.
- **Decoding** turns model predictions into text. Greedy decoding takes the
  most likely next token. Beam search keeps several partial translations in
  play. Minimum Bayes risk decoding (MBR-16) here picks the translation with
  the highest average agreement with the other 15 samples.
- **Repetition** flags repeated phrases or patterns within an answer.
  **Training overlap** looks for wording shared with a training target.
  These screens measure different failure modes. A fluent answer can still
  reproduce training text.

## Latin and Ancient Greek

### Does adding classical Latin help both languages?

One MiniCPM5 model handled all six directions among Latin, Ancient Greek and
English. The first version had just 148 classical Latin pairs alongside biblical
material. The second had 1,669. Both trained for two supervised epochs.

**Held-out test · E7 versions 1 and 2**

Each row uses the same 200 examples for both versions.

| Direction | v1 | v2 | Change |
|---|---:|---:|---:|
| Latin → English | 34.04 | 37.74 | +3.70 |
| English → Latin | 25.03 | 29.54 | +4.51 |
| Ancient Greek → English | 41.80 | 41.71 | −0.09 |
| English → Ancient Greek | 30.38 | 29.91 | −0.47 |
| Greek → Latin, biblical | 41.41 | 36.98 | −4.43 |
| Latin → Greek, biblical | 37.22 | 37.23 | +0.01 |

Latin improved in both directions while Greek-to-English barely changed.
English-to-Latin generation still had a serious repetition problem. The detector
flagged 65 of 200 v1 outputs and 60 of 200 v2 outputs. Scoring only the 140
unflagged v2 outputs would raise 29.54 to 37.86 and hide those failures.

### What survived the length limit?

**Development only · E7 version 3**

The revised training pool held **14,309 Latin–English pairs across 77 work
identifiers**. A 20% word-share cap kept 7,376 of 19,771 available Livy pairs.
The 700 pairs tagged secular Late Antique came from Claudian (544), Ausonius
(143) and Boethius (13). The Greek–English pool had 42,833 pairs before sampling.

An initial 1,024-token run dropped many long historical alignments. The revised
run (P0c) used shorter aligned segments and a 1,536-token limit. It retained
14,303 Latin–English examples per direction and all 941 distinct historical
Greek–Latin pairs. The latter included Cicero, Boethius, Agathias and Ficino.

| Direction | Epoch 1 | Epoch 4 | Epoch 5 |
|---|---:|---:|---:|
| Latin → English | 38.90 | 41.04 | 39.71 |
| English → Latin | 26.43 | 35.14 | 35.84 |
| Ancient Greek → English | 34.80 | 38.72 | 38.64 |
| English → Ancient Greek | 27.30 | 34.27 | 34.47 |
| Greek → Latin, historical | 22.08 | 30.42 | 28.76 |
| Latin → Greek, historical | 14.18 | 18.33 | 16.77 |
| **Six-direction mean** | **27.28** | **32.99** | **32.37** |

Epoch 4 had the highest mean across five recorded epochs. Each direction used
only **30 development examples**, which froze English-to-Latin two epochs
before its own development peak. The direct Greek–Latin evaluation also changed
from biblical verse matches to historical translations.

**Held-out test · E7 version 3 (`P0c`, Epoch 4 adapter)**

The selected Epoch 4 adapter was evaluated across all six directions (`n = 200`
passages per direction, greedy decoding with `max_new_tokens = 256`):

| Direction | chrF2 | 95% CI | Repetition flags | Hit 256-token cap |
|---|---:|---|---:|---:|
| Latin → English | 40.96 | 36.21–45.22 | 11 | 4 |
| English → Latin | 33.33 | 29.71–35.98 | 25 | 24 |
| Ancient Greek → English | 40.92 | 36.48–45.70 | 12 | 10 |
| English → Ancient Greek | 27.43 | 23.10–33.40 | 19 | 55 |
| Greek → Latin, historical | 23.97 | 22.85–24.89 | 22 | 21 |
| Latin → Greek, historical | 21.35 | 15.95–22.97 | 10 | 21 |

`E7 v3 P0c` **passed** the study's Apache-2.0 verbatim memorization gate: across
1,534 checked generations, only 11 (**0.717%**) shared an eight-word span with
any indexed training target, well below the 5% threshold (in contrast to
[E9a](#egyptian-and-german), which remains quarantined).

### Why E7 v3 underperformed: December 17 forensic retrospective

Replaying the exact Stage-1 continued-pretraining sampler (`2,195` steps,
`17,981,440` target tokens) showed that `E7 v3` was an exploratory, budget-boxed
pilot rather than a real test of linguistically educated pretraining:

- **Most educational corpora stayed unopened.** Shuffling and truncating at the
  18M-token budget halted ingestion after 46% of prepared documents. Only
  **220,957 words (`508,692` tokens, 2.83% of CPT)** came from language studies
  and grammars across Latin and Greek combined. Entire reference collections—
  *Lewis & Short* (42,884 Latin lemmas), *LSJ* (89,648 Greek lemmas), *Kaikki*
  morphological tables, and over 94% of *Allen & Greenough*, *Lane*, *Bennett*,
  and *Brugmann*—sat unread.
- **Greek tokenization inflation.** Polytonic Greek required **5.20 tokens/word**
  under the MiniCPM5 tokenizer versus **2.32 tokens/word** for Classical Latin
  (2.24× denser), silently turning a nominal 70/30 Latin/Greek word mix into a
  roughly 50.8%/49.2% primary token split and exhausting the token budget early.
- **Evaluation truncation.** An omitted length override left `max_new_tokens =
  256` on the six-direction test run, cutting off **55/200 (27.5%)**
  English-to-Greek and **24/200 (12.0%)** English-to-Latin outputs mid-sentence.

### Comparing E7 v3 P0c, Qwen 4 35B-A3B and OPUS Latin specialists

**Matched `n = 25` comparison against `Qwen 4 35B-A3B IQ3` (December 17, replayed December 20).**
Each row joins the same 25 passages by ID. The specialists are `E7 v3 P0c` for
Latin and Greek and `K2 E6c MBR-16` for Akkadian.

| Matched direction | N | Specialist chrF2 | Qwen 4 IQ3 chrF2 | Qwen truncations |
|---|---:|---:|---:|---:|
| English → Latin | 25 | 34.75 | 42.74 | 0 |
| Latin → English | 25 | 42.85 | 45.46 | 0 |
| English → Ancient Greek | 25 | 34.53 | 31.18 | 24 |
| Ancient Greek → English | 25 | 43.24 | 48.09 | 0 |
| Akkadian → English | 25 | 51.86 | 32.00 | 1 |

On English → Latin, `Qwen 4 IQ3` led `E7 v3 P0c` by +7.99 chrF2 (paired family
bootstrap 95% CI +4.70 to +11.84 across 14 work families), and retained +5.44
(+3.13 to +8.36; 43.27 vs 37.83) on the 22 pairs where both systems stopped
normally. Latin → English (+2.61, 95% CI ≈0.00 to +5.48) was inconclusive.
Because `Qwen 4 IQ3` hit its output limit on **24 of 25** English → Greek
examples, the Latin result does not generalize to Greek. On the 25 Akkadian
passages, external `ATF B2c` scored 65.35. These small overlap diagnostics
cannot separate model capability from prompt wording, tokenization, and length
caps.

**Short-utterance interpreter check (December 20).** For a human operator
reading short conversational Latin, I compared a local `Qwen 4 35B-A3B
UD-Q4_K_XL` server against the existing dictionary composer and gloss on 8
controlled utterances per direction covering subject/object role reversal,
negation, quantity, and uncertainty (temperature 0, no reasoning, 192-token
limit):

| Direction | Dictionary similarity | Qwen 4 Q4 similarity | Dictionary median | Qwen 4 Q4 median |
|---|---:|---:|---:|---:|
| English → Latin | 0.7735 | **0.9393** | 0.099 s | 1.182 s |
| Latin → English | 0.6752 | **0.9818** | 0.105 s | 1.244 s |

Similarity is Python's case-folded character sequence ratio against a single
draft reference, not translation accuracy. All 16 outputs finished cleanly
(~1.2 s median, 2.732 s maximum for Qwen). `Qwen 4 Q4` preserved both role
reversal and negation in both directions; the dictionary gloss turned a
negative statement into a question and obscured who saw whom on the
reverse-role utterance. Qwen is preferred as an operator reading aid alongside
the verbatim Latin source, but neither system is approved to generate
curriculum material.

**Staged OPUS (Marian) Latin specialists (December 18).** Four archived greedy
development panels (`n = 120` per direction across 8 works, aligned on sources,
references, and families with `E7`) compared a shared bidirectional OPUS model
against direction-specific OPUS specialists:

| Direction (120 dev items) | Shared OPUS | Specialist OPUS | Specialist minus shared (95% CI) |
|---|---:|---:|---:|
| Latin → English | 36.28 | **37.32** | +1.04 (+0.49 to +1.48) |
| English → Latin | 31.49 | **34.97** | +3.48 (+2.24 to +4.93) |

These intervals are descriptive work-resampled CIs on the same development set
used for epoch selection, and cross-panel scores cannot rank OPUS against E7 or
Qwen. The models are staged with deterministic pin verification and decoder
freezing; beam-4, MBR-16, and held-out comparisons remain pending.

### A Latin experiment that lost ground

The Granite 4.2 3B experiment T518-A trained on biblical Latin and English in
both directions. A retrospective chrF2 calculation matched the saved outputs
to all 52 classical CE1b references and the reversed versions of those pairs.

| Direction | Stock Granite 3B | Biblical fine-tune |
|---|---:|---:|
| Latin → English | 24.36 | 15.77 |
| English → Latin | 29.49 | 20.69 |

The fine-tune performed worse on this panel. The sample is small and the
experiment does not isolate genre from the other effects of fine-tuning.

### Latin readiness and the 50% explicit-linguistics curriculum rule

Following the `E7 v3` retrospective, I froze CPU-only supply accounting and
curriculum admission rules before authorizing any further Latin translator
training or synthetic data generation:

- **50% explicit-linguistics minimum in translator education.** Because random
  truncation in `E7 v3` reduced explicit grammar and language study to 2.83% of
  continued-pretraining tokens, any future translator education arm must
  protect at least **50% explicit linguistics** (`4,096,000` linguistic target
  tokens inside an `8,192,000`-token rehearsal budget at three passes or fewer,
  inventoried from `693,699` compact grammar tokens and `303,786` historical
  candidates). Subject allocations must be verified against attested supply
  before locking and preserved through sequence packing and loss masking; if a
  subject lacks attested supply, it stays open rather than being filled with
  repeated morphological paradigms.
- **Supervised-byte accounting for foundation education.** Ancient foundation
  post-training (`Forge Mini`) enforces a separate **65% educational / 35%
  authentic reading-replay** ratio measured strictly in **loss-bearing
  supervised target bytes**. An audit of an earlier pure-ancient explicit
  grammar baseline (`B2-E`, 93.20 MB target bytes) found that nominal document
  mixing had silently delivered **94.33% prose replay** (`87.92 MB` replay vs
  `5.28 MB` exercise targets) and chance preference (`250/500` natural,
  `244/500` native, `0/500` free-generation matches) once evaluated on balanced
  counterfactual pairs. Wave 1 foundation training remains strictly
  ancient-only (`0` English document leaks), reserving modern scholarly prose
  for Wave 2 (`30` percentage points explicit linguistics within a `58%`
  scholarly allocation).
- **Stage 04 and the 27M-word synthetic factory remain gated.** Neither a high
  `chrF2` score nor blind byte-critic perplexity qualifies a translator for
  synthetic corpus production. Stage 04 admission and the planned **27M-word**
  synthetic ancient curriculum (`55%` Latin / `30%` Greek / `15%` Akkadian)
  remain parked until per-direction translators clear independent valid/defect
  semantic checks (including active/passive participant-role canonicalization),
  authentic length-matched byte-LM `[P10, P90]` two-sided band-pass screening
  (never monotonic BPC ranking), and a 100k-word distributional diversity gate.

## Akkadian

### How much can decoding change the result?

K2 E6c used expanded Akkadian supervision after domain pretraining. For each
input, minimum Bayes risk decoding (MBR-16) sampled 16 translations and selected
the one with the highest mean sentence chrF2 against the other 15. The selector
never saw the reference. The same evaluation also generated a greedy baseline
from the epoch 4 adapter on the 366-pair build-v2 test set.

| Direction | Greedy | MBR-16 | Change |
|---|---:|---:|---:|
| English → Akkadian | 47.92 | 49.68 | +1.76 |
| Akkadian → English | 53.83 | 56.27 | +2.44 |

Both directions used temperature 0.7 and top-p 0.9. These are corpus scores
from a single comparison on a reused panel. The method costs more at inference
and can reward a mistake shared by many candidates.

### Per-direction qualification: MiniCPM5 E8 step 8,139 vs K2 E6c and ATF B2c

To test whether scaling the backbone from `K2-Horizon-0.9B` (1.08B parameters)
to `MiniCPM5-2B` (2.52B) after unified decontamination (`build-v2-366`,
`CE1-300`, and the 100-item long-context `E6d-100` holdout) improves both
Akkadian directions simultaneously, I trained `MiniCPM5 E8` on a 15M-token
10-language family continued-pretraining mix followed by 58,621 parallel
Akkadian pairs plus 9,172 multi-sentence stanzas assembled from adjacent
passages.

Completed greedy and four-beam evaluations at intermediate step 6,500 (0.78
epoch, lowest development loss `1.3054`) and step 8,139 (97.45% of Epoch 1)
showed a sharp directional asymmetry against `K2 E6c` (Epoch 4) and external
`ATF` baselines:

| Model & stored params | Decoding / checkpoint | `AKK → EN` (`build-v2`, 366) | `EN → AKK` (`build-v2`, 366) | `CE1-253` (`AKK → EN`) | `E6d-100` (`AKK → EN`) |
|---|---|---:|---:|---:|---:|
| `ATF B2c` (737.7M, external) | 4-beam | **64.94** | — | — | — |
| `ATF v4e` (~60M, external) | 4-beam | 51.85 | — | — | — |
| `K2 E6c` (1.08B) | Greedy, Epoch 4 | 53.68 / 53.83 | 47.49 / 47.92 | 46.28 | — |
| `K2 E6c` (1.08B) | 4-beam, Epoch 4 | 55.45 | — | — | — |
| `K2 E6c` (1.08B) | `MBR-16`, Epoch 4 | **56.27** | **49.68** | 47.50 | — |
| `MiniCPM5 E8` (2.52B) | Greedy / 4-beam, step 6,500 | 52.63 / 54.63 | 35.28 / 33.92 | 45.61 / 44.97 | 24.86 / 29.42 |
| `MiniCPM5 E8` (2.52B) | Greedy / **4-beam, step 8,139** | 52.94 / **56.10** | 32.60 / **31.67** | **47.63** / 46.27 | — / 28.61 |

*(The two greedy values listed for `K2 E6c` reflect the standalone greedy pass
and the greedy baseline recorded inside the `MBR-16` rollout harness; `E6c`
preceded the `E6d-100` holdout exclusion.)*

Three methodological conclusions follow from the step 8,139 results:

- **A larger backbone does not dominate both directions.** Into English,
  `MiniCPM5 E8` with standard four-beam search (**56.10 chrF2**, 14/366
  repetition flags; 53.31 with adjacent context, and **47.63** greedy / 46.27
  four-beam on `CE1-253`) nearly matched `K2 E6c`'s 16-sample consensus
  decoding (**56.27**) and edged past `K2 E6c` four-beam (**55.45**). In the
  reverse `EN → AKK` direction, however, `E8` at `<1` epoch lagged the smaller
  4-epoch `K2 E6c` specialist by more than 15 points (**31.67** four-beam with
  72/366 repetition flags, **32.60** greedy, 32.85 with context, versus
  **47.92** greedy and **49.68** `MBR-16` on `K2 E6c`). Candidate translators
  therefore qualify **independently per direction**.
- **Long-context tablet translation remains weak.** On the 100-item `E6d-100`
  multi-paragraph holdout, `E8` step 8,139 scored **28.61 chrF2** under
  four-beam search with 85/100 outputs flagging repetition.
- **Human multi-reference calibration explains cross-language `chrF2` scales.**
  Comparing independent human scholarly translations of the same works gives
  **44.88 chrF2** (95% CI 38.83–47.37; `n = 256` across 6 works) on Classical
  `lat → en` and **42.73 chrF2** (38.46–43.02; `n = 400` across 89 works) on
  Classical `grc → en`, whereas attested Akkadian scribal/orthographic variants
  agree at **80.99 chrF2** (`n = 400`) and standardized ORACC English formula
  translations agree at **93.94 chrF2** (`n = 177`). A score near 41 in
  literary Latin or Greek already approaches inter-human phrasing divergence,
  whereas 56–65 on ORACC Akkadian reflects formulaic project glossing and can
  still conceal severe clause or role errors.

### December 17 correction: external ATF B2c comparison and blind review

Earlier internal diagnostics comparing our Akkadian models against external
prior art (`ATF B2c`, 737.7M parameters) accidentally loaded an input-only file
with empty candidates. **Those earlier empty-candidate ATF comparisons are
withdrawn.**

Re-running on the native `ATF B2c` four-beam predictions matched all 366
`build-v2` Akkadian → English passages:

- **`ATF B2c` (4-beam):** **64.94 chrF2**
- **`K2 E6c` (Epoch 4, MBR-16):** **56.27 chrF2**
- **Difference (`ATF B2c` minus `E6c MBR-16`):** paired family bootstrap 95%
  interval **+6.53 to +10.92 chrF2**.

Qualifications apply: `ATF B2c` trained on roughly 454,000 contextual examples,
all 126 test tablets exist in public ORACC (exact ATF train-split overlap is
unverified), finish status is absent from the native exports, and no ATF
English → Akkadian arm is included.

On a 12-item Akkadian → English sample reviewed blindly by two isolated AI
assistant readers (without model names, scores, or keys; no independent human
expert gold standard; disagreements counted as unresolved):

| Akkadian → English (12 items each) | Usable as written | Minor edit | Major defect | Unresolved |
|---|---:|---:|---:|---:|
| ATF B2c (4-beam) | 4 | 0 | 4 | 4 |
| K2 E6c (greedy) | 4 | 0 | 8 | 0 |
| K2 E6c (MBR-16) | 4 | 1 | 7 | 0 |
| Qwen 4 35B-A3B IQ3 | 0 | 0 | 11 | 1 |
| Reference | 7 | 2 | 1 | 2 |

Both readers rejected all four injected comparator defects. Reference
disagreement, possible ORACC exposure, and the 12-item sample size preclude a
comparative expertise claim, while confirming that even scores in the 56–65
chrF2 range include substantial translation errors.

### Comparing model sizes on a common panel

The older CE1 Akkadian test contained 300 examples. Filtering removed 47 for
the shared 253-item comparison below. All rows translate Akkadian into English.
Decoding and training data differ, so small score gaps cannot establish a
model-size effect.

| Model | Evaluation setting | chrF2 on CE1-253 |
|---|---|---:|
| Granite 4.2 3B FT1b | Archived outputs | 40.14 |
| Granite 4.2 8B FT2-G8 | Archived outputs | 43.39 |
| Gemma 4 12B FT2-G12 | Archived outputs | 43.74 |
| K2 E6c | Greedy | 46.28 |
| MiniCPM5 E8 | 4-beam, step 8,139 | 46.27 |
| K2 E6c | MBR-16 | 47.50 |
| MiniCPM5 E8 | Greedy, step 8,139 | 47.63 |

### What changed during training

The initial English-to-Akkadian comparison used 4,157 training pairs. After
four epochs, K2 scored 34.46 and MiniCPM5 scored 40.13. Later K2 experiments
tested the starting checkpoint, prompt format and allocation of training
examples across directions.

| K2 experiment | English → Akkadian chrF2 on build-v2 |
|---|---:|
| B0, instruction model, forward only, epoch 8 | 38.27 |
| E0, one pass of continued pretraining, epoch 2 | 30.92 |
| E1, pretrained base, forward only / bidirectional, epoch 8 | 37.85 / 33.07 |
| E2, instruction model with assistant prompt, same two settings | 38.64 / 32.72 |
| E3, two pretraining passes with assistant prompt, same two settings | 34.90 / 32.31 |
| E5, reinforcement learning without / with a language-model reward | 32.17 / 31.23 |
| E6, multilingual cuneiform training, before / after reinforcement learning | 33.29 / 30.50 |

E6 included small amounts of Sumerian, Old Persian, Aramaic and Elamite.
Its Akkadian-to-English score fell from 39.12 to 38.10 after reinforcement
learning. Rewarding predictable ancient-language text could reduce repetition
while lowering agreement with the translation reference. The long-context
E6d experiment was paused before full evaluation.

## Synthetic-data screening audit (December 17)

To test whether current specialists could safely generate synthetic ancient
training passages, I audited the frozen `SD6` supply pilot (`E7 v1` greedy for
Greek; `K2 E6c` Epoch 4 `MBR-16` for Akkadian). Automated screening had already
narrowed 200 synthetic items per language to 17 Greek and 4 Akkadian
preliminary survivors (representing 15 and 3 distinct meanings).

Two isolated AI assistant contexts received independently randomized forward
packets without model, score, key, or gate status, froze all 265 forward
grades, and then assessed 137 reverse translations independently. Exact
agreement was 249/265 forward and 129/137 reverse (measuring AI-reviewer
consistency, not an independent expert gold standard). Both passes rejected all
16 swapped-target controls.

| Preliminary screen disposition | Usable as written | Minor edit | Major defect | Unresolved |
|---|---:|---:|---:|---:|
| Greek synthetic survivors (17) | **0** | 2 | 12 | 3 |
| Akkadian synthetic survivors (4) | **0** | 0 | 4 | 0 |
| Greek sampled rejects (66) | 0 | 1 | 63 | 2 |
| Akkadian sampled rejects (38) | 0 | 0 | 38 | 0 |
| Greek attested controls (30) | 25 | 2 | 0 | 3 |
| Akkadian attested controls (30) | 23 | 0 | 5 | 2 |

Neither pass judged a single synthetic survivor usable as written (**0/17
Greek** and **0/4 Akkadian**). Because no agreed usable synthetic translations
appeared in the sample, the false-rejection rate among usable synthetic outputs
is undefined. Five attested Akkadian pairs appeared to omit English clauses or
names and were quarantined from calibration pending alignment review.

**Decision.** Synthetic production remains parked, and neither `chrF2` nor
blind byte-critic scores select a production translator. Any future synthetic
pipeline requires an independent semantic qualification benchmark with verified
valid and defective controls before training data admission.

## Egyptian and German

### Did a high score pass the training-overlap check?

An early German-input pilot trained K2 and MiniCPM5 on 1,348 examples with
transliteration and hieroglyphic targets. The later **K2 E9a** specialist
trained for four epochs on Egyptian transliteration and German translations.
Of 159,412 directional examples, 158,915 fit the 512-token limit.

| Direction | Test examples | chrF2 | 95% bootstrap interval |
|---|---:|---:|---:|
| Egyptian → German | 500 | 51.41 | 47.00–55.96 |
| German → Egyptian | 500 | 59.83 | 54.45–65.68 |

Each direction covered 312 work clusters. The intervals use 2,000 cluster
bootstrap resamples. The two-direction mean of 55.62 masks large differences
by period. Pooling both directions gave 63.20 on 200 Earlier Egyptian examples
and 39.64 on 120 Late Egyptian examples.

**E9a failed the study’s memorization check and remains quarantined.** Of 1,000
predictions, 523 contained at least eight words. Of those, 88 (16.83%) shared a
sequence of eight consecutive words with a training target after case folding.
Both directions exceeded the 5% limit (55/310 into German and 33/213 into
Egyptian). This screen also catches recurring formulas; it cannot distinguish
conventional wording from memorized passages, so `E9a` weights remain withheld
until re-evaluated with item-level auditing and regularization below 5%.

## Old English and Old Norse

### Should every direction use the same checkpoint?

An Old English specialist (OE1) preceded a shared K2 model trained on 2,152
Old English and 7,507 Old Norse pairs. Development scores determined the epoch
and decoder for each direction before test scoring. The shared column uses
epoch 8 with greedy decoding. The stock column uses the original model
with greedy decoding.

| Direction | Test examples | Stock | Shared | Selected | Epoch and decoder |
|---|---:|---:|---:|---:|---|
| Old English → English | 256 | 21.20 | 38.52 | 39.39 | 7, four-beam |
| English → Old English | 256 | 14.03 | 31.28 | 33.64 | 8, MBR-16 |
| Old Norse → English | 534 | 14.16 | 34.97 | 36.76 | 6, MBR-16 |
| English → Old Norse | 534 | 9.99 | 29.93 | 33.48 | 8, MBR-16 |

**English → Old Norse isolates the decoding change.** Both runs used the
same epoch 8 weights. For this study I averaged sentence chrF2 in both
directions for each pair of candidates, so each candidate had an equal
turn as the reference. Selection used only the sampled translations.

| On the same 534 test passages | Greedy | MBR-16 |
|---|---:|---:|
| Repetition flags | 165 | 1 |
| Outputs reaching the generation limit | 265 | 170 |
| Empty answers | 0 | 0 |

A passage can count in both of the first two rows. Reaching the limit raises
a question about completeness even when the text does not repeat. For the
two directions into English, both the epoch and decoder changed, so the
table above cannot isolate the effect of either choice.

The Old English test covers **one work**. The Norse test covers **two sagas
and two Eddic poems**. Many passages from a few works give limited evidence
about other authors or genres. In a separate check for verbatim eight-word
matches against training text, all four directions fell below the study's 5%
threshold. The highest observed rate was 2.06% (11 of 534 Norse-to-English
outputs). This check cannot rule out other kinds of memorization.

## Earlier multilingual models

The first 355.6M-parameter full fine-tune improved translation by 10.25 chrF
points over its prompt baseline, but only 156 of 310 responses passed the
completion and format checks. Language modeling also deteriorated across the
nine evaluated languages. A Granite 4.2 3B adapter improved by 9.50 chrF
points over its own prompt baseline on the same pilot.

Subsequent experiments compared three Granite 4.2 adapters and a Gemma 4
adapter on the original CE1 and CE1b panels, with zero examples in the prompt.

| Translation panel | Items | Granite 3B FT1 | Granite 3B FT1b | Granite 8B FT2 | Gemma 12B FT2 |
|---|---:|---:|---:|---:|---:|
| CE1 Akkadian → English | 300 | 42.6 | 42.7 | 46.3 | 45.7 |
| CE1 Egyptian → German | 300 | 33.6 | 35.1 | 37.5 | 35.0 |
| CE1b Greek → English | 50 | 39.2 | 39.2 | 41.0 | 42.7 |
| CE1b Latin → English | 52 | 29.2 | 29.3 | 30.8 | 32.1 |

Replacing some training translations with model-generated alternatives (FT1-H)
gave no clear improvement over FT1. Adding roughly 15,000 biblical examples
in FT1b also produced no clear change. For the 3B model, Akkadian-specific
continued pretraining before fine-tuning raised the CE1 Akkadian score from
42.66 to 44.68 (paired gain +2.02, 95% interval +0.58 to +3.50). The 8B
multilingual pretraining experiment showed no clear overall gain.

## Local source-grounded educational generation on R9700 (December 21 to 23)

While synthetic ancient-prose translation remains parked pending semantic
qualification, a separate educational path needs **no machine-translated
ancient text**: generating source-grounded English reading-comprehension Q&A,
lexical and grammatical breakdowns, and misconception corrections anchored to
**verbatim quotations** from authentic Tier-A Classical Latin, Ancient Greek,
and aligned `E7` editions. Every generated packet is checked deterministically
before admission:

1. **Exact verbatim-quote grounding:** quoted ancient spans must appear
   verbatim in the supplied source passage (zero invented ancient prose).
2. **Surface quality and clean termination:** outputs must stop cleanly at EOS
   within budget with zero 4-gram repetition loops.
3. **13-gram holdout decontamination:** every candidate is screened against all
   development and sealed evaluation splits.

### Teacher provenance and dataset exclusions

An initial 4,820-packet run (`1.27` GPU-hours) accepted **4,440 lessons
(92.1%)** across two Apache-2.0 tier-2 teachers—`Gemma 4 26B-A4B` (`2,477 /
2,600` = **95.3%** accepted) and `Qwen 4 35B-A3B` (`1,897 / 2,100` = **90.3%**
accepted)—later expanding to **22,318** accepted source-grounded lessons inside
a **672,469-row (`50.87 MB` unique answer bytes)** modern educational pool for
`Forge V12`. Two strict provenance exclusions were enforced:

- **Granite 4.2 outputs excluded.** A `Granite 4.2 3B` tier-1 pilot on RTX 4060
  Ti accepted only `66 / 120` packets (**55.0%**, `24,691` accepted
  words/GPU-hour); all Granite 4.2 outputs are excluded from production
  `Forge V12` educational pools and from ancient-language semantic or lexical
  review.
- **Non-Apache `SmolTalk` subsets quarantined.** Auditing upstream conversation
  subsets quarantined `everyday-conversations` and `systemchats-30k` from
  production mixes, restricting `SmolTalk` intake strictly to verified
  Apache-2.0 subsets alongside `OpenAssistant` (`oasst1`, Apache-2.0 `oasst2`)
  and `Dolly-15k`.

### R9700 continuous-batching backend comparison (32 GB RDNA4)

To measure actual accepted educational throughput per GPU-hour and per
watt-hour on a single 32 GB Radeon AI PRO R9700, I ran a controlled concurrency
sweep across **48 representative source-grounded packets per concurrency level**
(`max_new_tokens = 320`, `0%` HTTP errors, **`0` reasoning tokens**) across
three serving stacks:

1. **`llama-server` (Vulkan continuous batching)** with a sliding-window client
   queue and host-RAM prompt caching disabled to eliminate cache-thrash and
   straggler drain barriers (`Gemma 4 26B-A4B UD-IQ4_XS` and `Qwen 4 35B-A3B
   UD-Q4_K_XL` with CPU per-layer embeddings).
2. **`vllm-radiance` (ROCm + `DFlash2` speculative decoding)** serving `Qwen
   3.8 27B-MXFP4`.
3. **Standalone C++20/HIP `Radiance`** serving Apache-2.0 `Qwen 4 35B-A3B
   IQR-V4` with 3-token `DFlash2` speculative decoding and NVMe disk-backed
   per-layer n-gram embeddings (`PLE`).

| Backend & teacher on R9700 (32 GB) | Concurrency | Aggregate decode tok/s | Raw gen words/GPU-h | Accepted answer words/GPU-h | Acceptance rate | Peak VRAM | Power | Accepted words/Wh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama-server` Vulkan · `Gemma 4 26B-A4B` | 1 | 90.0 | 131K | 86.5K | 95.8% | 13.1 GiB | 129 W | 671 |
| **`llama-server` Vulkan · `Gemma 4 26B-A4B`** | **8** | **210.2** | **406K** | **267.6K** | **95.8%** | **13.8 GiB** | **174 W** | **1,540** |
| `llama-server` Vulkan · `Gemma 4 26B-A4B` | 32 | 205.3 | 402K | 273.8K | 100.0% | 16.5 GiB | 166 W | 1,649 |
| `llama-server` Vulkan · `Qwen 4 35B-A3B` | 1 | 70.5 | 135K | 93.9K | 89.6% | 22.6 GiB | 159 W | 592 |
| **`llama-server` Vulkan · `Qwen 4 35B-A3B`** | **8** | **162.8** | **280K** | **208.5K** | **97.9%** | **23.0 GiB** | **137 W** | **1,525** |
| `vllm-radiance` ROCm · `Qwen 3.8 27B-MXFP4` + `DFlash2` | 1 | 47.0 | 119K | 74.0K | 91.7% | 28.5 GiB | 218 W | 340 |
| **`vllm-radiance` ROCm · `Qwen 3.8 27B-MXFP4` + `DFlash2`** | **8** | **230.1** | **585K** | **409.2K** | **97.9%** | **28.5 GiB** | **222 W** | **1,846** |
| Standalone `Radiance` HIP · `Qwen 4 35B-A3B IQR-V4` + `DFlash2` + NVMe PLE | 1 | 174.0 | 425K | 292.5K | 93.8% | 24.9 GiB | 216 W | 1,357 |
| Standalone `Radiance` HIP · `Qwen 4 35B-A3B IQR-V4` + `DFlash2` + NVMe PLE | 8 | 612.9 | 1.50M | 969.1K | 87.5% | 24.9 GiB | 225 W | 4,300 |
| Standalone `Radiance` HIP · `Qwen 4 35B-A3B IQR-V4` + `DFlash2` + NVMe PLE | 16 | 795.3 | 1.94M | 1.27M | 87.5% | 24.9 GiB | 225 W | 5,648 |
| **Standalone `Radiance` HIP · `Qwen 4 35B-A3B IQR-V4` + `DFlash2` + NVMe PLE** | **32** | **1,012.5** | **2.49M** | **1,764,467** | **91.7%** | **24.9 GiB** | **218 W** | **8,105** |

- **8.46× throughput gain on the same 35B MoE family.** Vulkan `llama-server`
  peaked around `C = 8` (`210.2` tok/s and `267.6K` accepted words/GPU-hour on
  `Gemma 4 26B-A4B`; `162.8` tok/s and `208.5K` accepted words/GPU-hour on
  `Qwen 4 35B-A3B`), plateauing at 57–71% GPU utilization. Moving to ROCm
  `vllm-radiance` with `DFlash2` lifted accepted throughput to `409.2K`
  words/GPU-hour at `C = 8`. Standalone C++20/HIP `Radiance` with `DFlash2` and
  NVMe PLE sustained 93.5–98.0% GPU utilization at `24.9 GiB` VRAM, reaching
  **1,012.5 aggregate decode tok/s** and **1,764,467 accepted answer
  words/GPU-hour** (`11.38 MB/GPU-hour`, **8,105 accepted words/Wh** at `218
  W`) at `C = 32`—**8.46×** faster than Vulkan `llama-server` on `Qwen 4
  35B-A3B` and **4.31×** faster than `vllm-radiance` `Qwen 3.8 27B`.
- **Why hidden chain-of-thought stays OFF for comprehension lessons.** Across
  all three backends, verbatim-grounded comprehension lessons achieved
  **91.7–97.9% acceptance with `0` reasoning tokens**. Enabling hidden
  chain-of-thought (`<think>`) on source-grounded comprehension and lexical
  breakdowns burns 3–5× more decode tokens and increases length-cap truncations
  for negligible accuracy gain. Hidden chain-of-thought is therefore kept
  **OFF** for high-volume source-grounded comprehension lessons and turned
  **ON** (with an explicit bounded token budget) strictly for multi-step
  `<actus>` tool-use trajectories, complex counterfactual construction, and
  unassisted ancient-language verification.

## Future work

- **Independent semantic qualification.** Before reopening synthetic-data
  production or admitting a translator, build an independent valid/defective
  control panel per language (measuring defect rejection, valid retention, and
  natural-output material error rate rather than relying on `chrF2` alone).
- **OPUS and source-budgeted Qwen comparisons.** Finish beam-4 and MBR-16
  decoder freezing on the staged OPUS Latin specialists and compare OPUS,
  source-budgeted `Qwen 4 35B-A3B Q4`, and `E7` on identical held-out inputs.
- **Controlled education-rich Latin CPT (gated).** Only if OPUS and Qwen leave
  a verified semantic, licensing, or deployment gap, run an equal-budget
  comparison between primary-only Latin CPT and education-rich CPT enforcing
  the 50% explicit-linguistics minimum (actually opening *Lewis & Short*,
  *Allen & Greenough*, and aligned bitext with per-direction adapters and
  `max_new_tokens >= 512`).
- **Longer training and checkpoint selection.** Compare longer epochs on
  Akkadian and Germanic models while tracking `chrF2`, repetition, and
  training overlap independently per direction.

## Sources and limits

The studies drew on ORACC and the State Archives of Assyria Online, the
Thesaurus Linguae Aegyptiae and AED, Perseus and First1KGreek editions,
public-domain translations, papyri.info, and Historica Pairs v2. Germanic
sources include the Old English Dependency Treebank, SagaDB and the Poetic
Edda. Historical editions, automatic passage alignment and modern editorial
choices all affect the reference texts.

The tables summarize saved training records, aggregate evaluation reports and
the explicitly identified retrospective Latin rescore. They do not establish
semantic accuracy, independent replication or suitability for scholarly use.
The repository publishes aggregate measurements only. Training passages,
predictions, benchmark answers, tokenizers and model weights remain outside
this release. See [third-party notices](THIRD_PARTY_NOTICES.md).
