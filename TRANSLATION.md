# Translation across ancient and historical languages

**Research snapshot · 16 December 2026** · [Project overview](README.md) · [Earlier experiments](RESULTS.md)

A translator can earn a better score simply because someone excluded its
worst outputs. In my English-to-Latin test, removing 60 repetitive answers
raised the score from 29.54 to 37.86 without changing a single translation.
I keep those answers in the headline scores and track repetition separately.

I used two approaches to improve the translations themselves. One changed the
texts the model learned from. The other kept the model fixed and changed how
it chose among possible answers.

[Latin and Greek](#latin-and-ancient-greek) · [Akkadian](#akkadian) ·
[Egyptian](#egyptian-and-german) · [Germanic](#old-english-and-old-norse) ·
[Earlier models](#earlier-multilingual-models) · [Sources](#sources-and-limits)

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
only **30 development examples**. The direct Greek–Latin evaluation also changed
from biblical verse matches to historical translations. A held-out v3 comparison
is still needed to measure progress over v2.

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

Four-beam search scored
55.45 into English on K2 E6c and 56.10 on MiniCPM5 E8 at step 8,139.
E8 used 58,621 parallel pairs plus 9,172 longer examples assembled from
adjacent passages. That checkpoint was just short of a full supervised epoch.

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

**E9a failed the study’s memorization check.** Of 1,000 predictions, 523
contained at least eight words. Of those, 88 (16.83%) shared a sequence of
eight consecutive words with a training target after case folding. Both
directions exceeded the 5% limit (55/310 into German and 33/213 into Egyptian).
This screen also catches recurring formulas. It cannot distinguish conventional
wording from memorized passages.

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

## Future work

- **Longer training.** I plan to compare epochs 5–8 for Akkadian and 9–12
  for Old English and Old Norse against the existing checkpoints. I’ll track
  chrF2, repetition and training overlap separately for each direction.
- **Checkpoint selection.** In the Germanic study, both directions into
  English used earlier checkpoints than the reverse directions. I want to
  test whether that pattern holds with decoding fixed and checkpoints
  selected on development data.
- **Latin and Greek.** Evaluate the expanded model on held-out passages.
  Compare versions on shared examples and report historical Greek–Latin
  translations separately from biblical verse matches.
- **Memory use.** One possibility is QLoRA, which keeps the base weights
  quantized while training adapters. I’d measure whether the memory savings
  justify any change in MiniCPM5’s Akkadian translation quality.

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
