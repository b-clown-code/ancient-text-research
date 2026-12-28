# Experiments in retrieval, language modeling, and recurrent byte-level mechanisms

[Project overview](README.md) · [Translation & local generation](TRANSLATION.md) · [CPU examples](SETUP.md)

Sections 1–9 archive the November 2026 retrieval, tokenizer, pretraining, and
forgetting-repair experiments (through November 16). Section 10 covers the
December 19–20, 2026 pre-300 CE Roman foundation inventory and `Forge Mini`
(`165.4M`) Stage-I mechanistic diagnostics. Section 11 adds the December 21–28,
2026 pure-ancient Wave 1 `<actus>` tool-use study on `Forge Mini`, cross-scale
byte-distance copying probes, and the five-milestone `E0` loop-probe emergence
and `E08` atomic-digit `selective_backbone` SFT progression (`v4 → v7` vs an
equal-byte continued-pretraining control) on `Forge V12` (`775.2M`). The
runnable examples in this repository use generated data; reproducing the full
measurements requires the original private inputs and checkpoints.

**How to read the November training curves.** Later checks found that training
and validation shared passages and that keeping weights in BF16 hurt training.
Treat the original loss curves as historical measurements. The effect of
progressive growth on unseen works with FP32 weights remains untested.

- [Retrieval pilot](#retrieval-pilot) and [GPU throughput](#cuda-and-rocm-microbatch-comparison)
- [Tokenizer and training curves](#tokenizer-and-training) and [follow-up audits](#later-findings-that-qualify-the-results-above-2026-11-08)
- [Family-based splits](#data-release-v9-and-the-validation-overlap-repair-2026-11-08) and [the 355.6M-parameter model](#a-3556m-parameter-run-and-full-validation-scoring-2026-11-10-to-2026-11-12)
- [Fine-tuning](#sft-pilot-translation-gains-and-loss-of-language-model-quality-2026-11-14) and [retention experiments](#sft-forgetting-repair-stages-0-and-1-2026-11-14-to-2026-11-16)
- [Pre-300 CE Roman foundation and Forge Mini Stage-I diagnostics (2026-12-19 to 2026-12-20)](#pre-300-ce-roman-foundation-and-forge-mini-stage-i-diagnostics-2026-12-19-to-2026-12-20)
- [Pure-ancient Wave 1 tool use, Forge V12 loop emergence, and E08 atomic-digit SFT (2026-12-21 to 2026-12-28)](#pure-ancient-wave-1-tool-use-forge-v12-loop-emergence-and-e08-atomic-digit-sft-2026-12-21-to-2026-12-28)

## Retrieval pilot

The reported evaluation used a 35,000-passage pilot index and 150 queries: 120
answerable queries spanning thematic paraphrase, metadata constraints,
cross-lingual concepts, and technical topics, plus 30 hard-negative controls.
The stored relevance labels were constructed using retrieval rank, system
agreement, and top-result fallback (3,246 positive judgments); they were not
independently adjudicated. Treat these values as diagnostics against that
constructed label set, not as independent evidence of semantic relevance.
Recall@10 and MRR@10 cover the 120 answerable queries; non-empty rate covers the
30 unanswerable controls. Latencies are the historical report's end-to-end
measurements, including query tokenization/inference, lexical search, fusion,
and graph expansion; they are not a fresh benchmark of this curated snapshot.

| Retrieval mode | Recall@10 | MRR@10 | Non-empty rate on unanswerable queries | Mean latency | P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical (BM25 / FTS5) | 0.3065 | 0.7500 | 0.4667 | 7.07 ms | 32.26 ms |
| Dense (MiniLM-L12) | 0.3330 | 0.8296 | 1.0000 | 12.18 ms | 72.67 ms |
| Hybrid (reciprocal-rank fusion, k=60) | 0.4567 | 0.9750 | 1.0000 | 12.28 ms | 49.39 ms |
| Hybrid plus graph proximity (weight 0.1) | 0.4441 | 0.8681 | 1.0000 | 22.22 ms | 70.05 ms |

The hybrid row had the highest reported Recall@10 and MRR@10 on this constructed
benchmark. Adding graph proximity raised the reported metrics from 0.2962 / 0.7003
for the corresponding hybrid-graph baseline to 0.4441 / 0.8681, but remained
below hybrid without graph boosting. The graph represents passage/work/document
membership, not validated semantic relations. A non-empty result for an
unanswerable query is not itself a false claim, and these rates do not measure
refusal quality, citation correctness, or entailment. Current project review
also flags held-out exposure and label-construction limitations, so the
historical benchmark does not establish independent application quality.

## Tokenizer and training

Gate 1 compared byte-level BPE vocabularies using the same deterministic,
train-only sample: 182,403 fitting records, 20,026 tokenizer-only evaluation
records (which remain in the original training split), and up to 500,000 sampled
words per language. All three candidates round-tripped the multilingual
evaluation text without normalization.

| Vocabulary | Language-balanced tokens/character | Tied embedding parameters at width 576 | BF16 embedding table |
| ---: | ---: | ---: | ---: |
| 16,384 | 0.4218 | 9.44M | 18 MiB |
| 32,768 (selected) | 0.3922 | 18.87M | 36 MiB |
| 49,152 | 0.3783 | 28.31M | 54 MiB |

The 32K candidate's balanced token-per-character score was 3.7% worse than the
49K candidate, within the 5% selection tolerance, while saving 9.44M tied
embedding parameters and 18 MiB of BF16 embedding weights. The 16K candidate
scored 11.5% worse than the best candidate. This comparison does not imply
equal quality for every language/script: language-level scores vary, some
groups have smaller evaluation samples, and the tokenizer-only sample remains
inside the original training split. The full corpus was not tokenized for this
gate, and Gate 1 itself did not train a model.

Gate 5 trained a 135.03M-parameter model with a frozen 32K tokenizer, BF16,
1,024-token sequences, AdamW, microbatch 1, gradient accumulation 8, and a
balanced random sampler on a Radeon AI PRO R9700 using ROCm. The six-language
training validation set used 32 fixed batches per language in Gate 5. Progressive
12→20→30-layer growth used identity-initialized inserted blocks.

| Comparison | Tokens | Macro validation CE | Estimated FLOPs | Trainer time |
| --- | ---: | ---: | ---: | ---: |
| Fixed depth, seed 20261103 (Gate 4) | 20.005M | 6.1578 | 18.332 PF | 2,767.0 s |
| Progressive, seed 20261103 (Gate 4) | 20.005M | 6.1100 | 14.796 PF | 2,190.9 s |
| Fixed depth, seed 20261104 | 20.005M | 6.1365 | 18.332 PF | 2,771.7 s |
| Progressive, seed 20261104 | 20.005M | 5.8921 | 14.796 PF | 2,220.5 s |
| Fixed depth, seed 20261104 | 100.008M | 6.0560 | 91.643 PF | 13,597.3 s |
| Progressive, seed 20261104 | 100.008M | 5.3510 | 88.107 PF | 13,133.5 s |
| Progressive, seed 20261104, equal-FLOP continuation | 103.866M | 5.3294 | 91.643 PF | 13,658.1 s |

Progressive growth used 19.3% fewer estimated FLOPs than fixed depth at 20M
tokens in both seeds; at 100M it used 3.86% fewer estimated FLOPs and 3.41%
less trainer time. At equal estimated compute it processed 3.86% more tokens.
FLOPs are model-based estimates, not hardware-counter measurements. The 100M
comparison has only one seed; its validation uses a small fixed sample. Fixed
depth's Egyptian validation CE rose from 3.9277 at 20M to 7.7613 at 100M, an
unexplained regression. Progressive growth scored lower than fixed depth across
the six languages at the 100M equal-token and equal-FLOP endpoints in this run,
but this does not establish a general advantage. The [follow-up audits](#later-findings-that-qualify-the-results-above-2026-11-08)
explain the precision and validation issues affecting both curves.

![Macro validation loss against tokens processed](pretrain/GATE5-LOSS-VS-TOKENS.svg)

![Macro validation loss against estimated compute](pretrain/GATE5-LOSS-VS-FLOPS.svg)

## CUDA and ROCm microbatch comparison

The matched benchmark used the same 135M model, 1,024-token sequences, BF16,
AdamW, initialization, tokenizer, and ordered batches. Each configuration had
five warmup updates followed by 100 measured optimizer updates (819,200 measured
tokens); CUDA and ROCm used different PyTorch builds.

| GPU / backend | Best tested microbatch / accumulation | Throughput | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: |
| RTX 4060 Ti / CUDA | 4 / 2 | 15,237 tokens/s | 2.70 / 2.94 GiB |
| Radeon AI PRO R9700 / ROCm | 8 / 1 | 24,548 tokens/s | 4.23 / 4.53 GiB |

At the matched 4 / 2 setting, the R9700 reached 22,993 tokens/s, 50.9% above
the 4060 Ti. The best tested microbatch was backend-specific. This is a result
for these devices, software stacks, and benchmark settings; vendor GPU-busy
sampling differs and should be treated as directional context.

## Later findings that qualify the results above (2026-11-08)

Two follow-up checks in the private research workspace affect how the Gate 5
and earlier training numbers should be read. Both are summarized here at the
aggregate level; the underlying receipts and corpus-derived files are not
included in this repository.

**Pure BF16 training hurt at this horizon.** A preregistered, paired
100M-token test on the same 135M-class model compared pure BF16 (weights and
optimizer state in BF16, as in this repository's `pretrain/train.py`) with FP32
weights plus BF16 autocast. Both arms used identical training batches and an
identical evaluation set. The FP32-weight arm finished 1.645 nats lower in
macro validation loss (4.929 vs 6.574) and was better on all five validation
streams; the preregistered threshold was 0.05 nats. It cost about 6.7% in
throughput and 14% in peak reserved VRAM. This is one seed pair, and the
mechanism (frozen second moments and rounded updates are consistent with the
result) was not isolated. Consequently, training runs made with the pure-BF16
trainer, including the Gate 5 fixed-vs-progressive comparisons above, are
treated as compromised in absolute terms. The paired comparison within each
Gate 5 run remains internally consistent, but whether progressive growth's
advantage persists with FP32 weights has not been tested.

**Validation overlapped training data.** A split-overlap audit found that some
validation streams share long n-grams with training data, because copies or
parallel witnesses of the same works appear under different sources. In the
worst stream, 84.7% of evaluated tokens belong to records with at least half
their 8-grams present in train; other streams ranged from roughly 6% to 12.5%,
and one small stream showed essentially none. Absolute validation losses in
this document therefore should not be read as generalization to unseen texts.
Paired comparisons that share an evaluation set are unaffected in design, but
their size on filtered streams was not measured.

Newer private data releases address the overlap by splitting by text family and
by removing certain sources; they are not part of this snapshot. A compact
trainer with the FP32-weights/BF16-autocast precision policy was later added as
`pretrain/train_v2.py` (see [SETUP.md](SETUP.md)); it is not the private trainer
that produced the results below.

## Data release V9 and the validation-overlap repair (2026-11-08)

A new private data release (V9, published 2026-11-08) was built to address the
validation overlap described above. It splits train and validation by text family
(copies and parallel witnesses of one work stay on the same side) and removes
certain sources by decision; it is not part of this repository. It holds 3,502,721
rows in 12 languages and a new 32,768-entry byte-level BPE tokenizer fitted for it,
with 745.2M training and 24.0M validation content tokens. Its release validator
passed 27 of 27 checks; a separate date-view validator recorded some failing
checks that were reviewed and accepted. Its default date views are accepted upper-bound views
(composed or attested by a given date), not dates of physical witnesses.

The split-overlap audit was re-run on the new validation set (measured before a
final safety-net step removed a small number of further validation records).
Share of validation 8-grams also found in train (exact word-level matching, so
these are lower bounds):

| Validation stream | V8 split | V9 |
| --- | ---: | ---: |
| Latin, canonical literature stream | 72.3% | 0.9% |
| Latin, large literature collection | 23.8% | 8.7% |
| Egyptian | 14.2% | 2.9% |
| Greek | 9.5% | 2.8% |

Limits that apply to V9: Arabic, K'iche', and Tamil have no validation rows, and
Tibetan and Coptic validation exists only in a derived view with 1 and 8 text
families; fourteen very small streams are marked too small to quote on their own;
one Latin corpus still repeats text within works. Stream-level percentages are
sensitive to small samples (the first stream has only 129 validation records in V9). V9 losses are not comparable with losses from the
earlier splits.

## A 355.6M-parameter run and full validation scoring (2026-11-10 to 2026-11-12)

The first run on V9 used the FP32-weights/BF16-autocast trainer, a
warmup-stable-decay learning-rate schedule, and a curated Latin stream in which
repeated copies of the same work were reduced to one (curated Latin 87.9M to 37.8M
tokens). The model has 355,598,208 parameters. A 324M-token stable phase plus a
36M-token decay phase ended at 360,005,632 tokens. The same run was then continued
to 750,002,176 tokens (a stable phase to 675M tokens and a second decay phase). Both
stages were checked against their reports: finite losses and gradient norms, and
final learning rate at the configured floor. Training-stream losses are diagnostic
only.

Both final checkpoints were scored on the full V9 validation view with a
preregistered protocol: 135,906 documents and 24,142,445 scored targets in nine
languages, with exact per-document scoring, bits per character (bpc), and
document-family-cluster bootstrap intervals. Scoring used FP16 autocast with FP32
accumulation. A separate preregistered gate compared FP16 with FP32 scoring on a
sample of 796,198 targets (mean absolute difference 1.4e-3 nats, 99th percentile
5.6e-3, no non-finite values), and an additional guard did the same for the 750M
checkpoint on the six smallest languages. Agreement with FP32 for Latin, Greek,
Sanskrit and long-window targets is therefore inferred from the 360M-token sample,
not measured on every target. Differences below about 1e-3 bpc should not be
interpreted.

Bits per character on V9 validation (lower is better). Delta is the 750M-token
value minus the 360M-token value; "families" is the number of independent text
families in the stream:

| Language | 360M tokens | 750M tokens | Delta (95% CI) | Families |
| --- | ---: | ---: | --- | ---: |
| Akkadian | 1.1833 | 1.1156 | -0.068 (-0.073, -0.063) | 259 |
| Greek | 1.4192 | 1.3587 | -0.061 (-0.066, -0.057) | 198 |
| Latin (de-duplicated) | 1.5319 | 1.4640 | -0.068 (-0.071, -0.065) | 186 |
| Sanskrit | 1.9758 | 1.9066 | -0.069 (-0.078, -0.063) | 37 |
| Syriac | 2.1283 | 2.0471 | -0.081 (-0.094, -0.067) | 22 |
| Egyptian | 2.6078 | 2.4843 | -0.123 (-0.136, -0.113) | 436 |
| Sumerian | 2.2163 | 2.1024 | -0.114 (not gated) | 16 |
| Coptic | 2.7313 | 2.6280 | -0.103 (not gated) | 8 |
| Tibetan | 3.4767 | 3.4550 | -0.022 (not gated) | 1 |

Unweighted macro over the nine languages: 2.1412 bpc at 360M tokens, and the
macro delta is -0.079 (descriptive). Six languages with at least 20 families
improved by more than the preregistered 0.022 bpc threshold; none regressed.
Languages with fewer than 20 families are listed without a verdict, and their
intervals are too narrow to be evidence. The Latin headline uses a de-duplicated
subset of the validation records (raw 1.5175 at 360M and 1.4505 at 750M, same
direction). Tibetan has 7,840 characters from one family, Coptic 77,308 characters.

Against byte-level 5-gram baselines fitted on matching training text (available
for only three small languages; larger streams are not fitted), the model was
better for Akkadian (margin +0.735 bpc at 360M, +0.803 at 750M) and Coptic
(+0.977, +1.080) and worse for Tibetan (-0.155, -0.133), the 7,840-character
sample. The 360M-to-750M change combines more tokens, more passes over the curated
stream, and learning-rate decay to the floor; the comparison cannot separate them
and makes no causal claim. One run per size. The per-language ordering by bpc was
the same under FP16 and FP32 scoring in the gate sample. The V9 validation set
is not a sealed test set.

## Supervised datasets and local reviewer comparisons (2026-11)

Four separate supervised fine-tuning datasets were curated in the private
workspace (no model training, and none is released here): v1 has 3,984 examples
(3,963 grammar annotations and 21 translations individually checked for alignment by non-specialists); v2 has
34,326 source-grounded examples; v3 holds 42,000 curation rows, including 7,674
Egyptian sign-representation alignments; and v4 holds 37,024 rows. v4 exists
because a post-publication check found that the Egyptian rows added in v3 had not
been reconciled with the source work-group splits: only 2,698 of the 7,674 were
cleared as training data, 110 were validation-linked, and 4,866 had no resolvable
split, so v4 keeps the cleared rows and holds the rest. The frozen v3 files were
left unchanged and annotated with an erratum. (An unrelated count inconsistency in
a v2 README, 34,495 versus 34,326, is resolved in favour of the hash-bound receipts.)

A sufficiency audit of v4 against the V9 tokenizer (37,024 examples, 24.2M tokens)
found that it supports a narrow demonstration pilot (Latin grammar annotation,
Egyptian sign rendering, and Coptic/Greek-to-English translation) but not a general
assistant. Measured limits: seven of the twelve V9 languages have no examples, one
collection supplies 38.5% of examples, 13.9% of examples exceed 1,024 tokens, there
was no held-out split, and 97 inputs and 405 outputs had at least half of their
8-grams in V9 validation text. A later, larger internal SFT set passed the same
overlap check with zero matches; its details are not reported here.

Two bounded comparisons of local open-weight language models as source-pair
reviewers used 40 candidate source pairs (10 each in four languages) plus 8
blinded non-training controls. In the first round, three models returned a valid
structured assessment with an exactly matching quoted span for 36, 46 and 42 of 48
cases; in a second round on a frozen panel, the model with the highest count
produced valid, exact-span assessments for 37 of 40 authentic and 6 of 8 control
cases. These are completion and
format rates, not accuracy: nobody who reads the languages checked the judgments,
and no model ranking by correctness is made.

## SFT pilot: translation gains and loss of language-model quality (2026-11-14)

A pilot fine-tuned the 750M-token checkpoint on the larger internal SFT set (full
weights, learning rate 1e-4, one epoch) and compared it with prompted and
LoRA-adapted third-party open-weight models.

Its confirmatory evaluation used a held-out translation panel (310 items in 53
groups), scored once per arm after every selection was committed, with
reference-based chrF (closeness to a reference translation, not correctness; no
reader of the languages checked the outputs). Fine-tuned model minus the prompted
base model on translation chrF: +10.25 (95% CI +8.61 to +12.04) against a
preregistered margin of +5, supported. A LoRA-adapted third-party model gained
+9.50 (+6.36 to +11.55) over its own prompted baseline, also supported. The
fine-tuned model did not reliably follow the required output format: 156 of 310
outputs (50.3%) were complete and well-formed, against a 95% gate (fail), and its
gain on the broader task score came from translation alone. Some cells are thin
(Sanskrit translation has 2 groups). These are one seed per arm.

The second measured outcome concerns language modeling:
full validation scoring (the same scorer as above) gave a macro
delta of +0.882 bpc relative to the 750M-token parent, and all nine languages were
worse (Greek +0.235, Latin +0.474, Sanskrit +0.281, Egyptian +0.598, Akkadian
+0.491, Syriac +2.808; Tibetan, Coptic and Sumerian +0.996, +1.177 and +0.878 but
not gated). The study did not test the cause: it had no replay arm and no
lower-learning-rate arm, and this is one seed.

## SFT forgetting-repair: Stages 0 and 1 (2026-11-14 to 2026-11-16)

A follow-up asked whether that language-model loss can be reduced without losing
the translation gain. All numbers here use document-disjoint development splits of
the V9 validation view (47,330 retention-development documents) and a development
translation panel (reference-based chrF, 198 confirmatory items). Two held-out
sets, one for retention and one for translation, were deliberately not scored or
read for any repair arm at these stages (the held-out translation panel is the one
the pilot's own confirmatory evaluation used, and the parent's and pilot's
full-validation scores above include the held-out retention documents).

*Stage 0 (forward-only, existing and interpolated checkpoints).* Delta is bpc minus
the parent's, on the retention development set, so the pilot's +0.907 here differs
from the +0.882 on the full validation view above only by evaluation set:

| Checkpoint | Macro delta bpc | Translation chrF |
| --- | ---: | ---: |
| Parent (750M tokens) | 0 | 5.3 |
| Short schedule, LR 1e-5 | +0.026 | 10.5 |
| Short schedule, LR 3e-5 | +0.069 | 14.4 |
| Short schedule, LR 1e-4 | +0.236 | 17.2 |
| Full schedule, LR 1e-4 (the pilot) | +0.907 | 23.3 |

No existing checkpoint or weight interpolation gave pilot-level translation at a
retention cost under +0.10 bpc, and interpolation was no better than the
low-learning-rate points. The small-language deltas rest on very small samples (for
example, Tibetan has 1,417 content tokens in this set). A reading that the loss has
two components (a global cost of the update size, and drift in embedding rows of
tokens the fine-tuning data never uses, notably for Syriac) is an inference; the
checkpoints could not separate them. The development panel's translation score has
too few independent groups to resolve a 2 chrF difference (paired half-widths 1.8
to 2.9 chrF), which carried into the next stage.

*Stage 1 (three trained arms, one seed each, a short schedule of 873 steps).* Arms
compared a frozen tied embedding (1a), 5% language-balanced replay of pretraining
text (1b), and 20% replay (1c) against the same recipe without a remedy
(reference):

| Arm | Macro delta bpc vs parent (95% CI) | Dev chrF |
| --- | --- | ---: |
| Reference (LR 1e-4, no remedy) | +0.236 (+0.227, +0.245) | 17.23 |
| 1a frozen embedding | +0.095 (+0.092, +0.099) | 16.88 |
| 1b 5% replay | +0.030 (+0.027, +0.034) | 16.35 |
| 1c 20% replay | -0.017 (-0.020, -0.014) | 17.21 |

All three cut the retention loss while differences in translation chrF were not
resolvable. Caveats: one seed and one learning rate; the intervals resample
documents and do not include seed variance; Greek, Latin and Sanskrit remained
+0.04 to +0.06 above the parent under 20% replay; and the 20% arm's negative macro
delta is not a repair beyond the parent in any strong sense, because replay
re-exposes the smallest languages (Tibetan has only 102 replay windows per pass,
and the arm drew about 80% of them again). Freezing the embedding removed most of
the Syriac loss (+0.386 to +0.036), which is consistent with, but does not prove,
embedding drift as its cause.

*Duplicate screen of the replay pool (CPU).* A containment check (13-gram) of the
replay windows against the retention documents found the Stage 1 pool touched 4 of
47,330 development documents (label REPLAY_OVERLAP). Re-scoring with those
documents removed left every Stage 1 decision unchanged (macro deltas moved by at
most 1e-5). The rule cannot see very short documents (all Tibetan documents here are
under 50 characters), so it does not explain the Tibetan score under 20% replay or
show that no Tibetan overlap exists.

*Power analysis for the final comparison.* A projection of the translation
test's precision found that a 2 chrF margin is not resolvable at the held-out
panel's size: the maximum projected paired half-width is 6.7 chrF (a derived
projection, not a measurement), mostly because some languages have only about 1 to
2 effective independent groups. The projection was corrected twice after the fact
(suggested margins 14.0, then 7.5, then 10.0 chrF; the first two are superseded,
and 10.0 was not adopted: Stage 2 keeps a 2.0 chrF margin, see below).
Consequently an arm whose translation is not essentially equal to the pilot's is
expected to be labelled inconclusive rather than preserved or degraded, and a
future "retention repaired" label would certify retention, not translation parity.
A rebalanced translation panel is being designed separately.

## Selective-precision pilot (2026-11-15)

A small exploratory study asked whether storing and updating selected parameters
(the 32,256 normalization weights) with higher-precision arithmetic improves
training of the 750M-token checkpoint. In replays of recorded gradients,
single-rounding updates with FP32 moments cut the numerical trajectory error
against an FP64 reference by about 9.8x at LR 3e-5 and 7.6x at 3e-6. In three
matched 512-step runs (4,194,304 tokens each, learning rate 3e-6) no quality
improvement appeared:
correction minus production was +0.000077 bpc (95% interval -0.000025 to
+0.000183) on a 570-document development set, against a predeclared criterion of
at most -0.002. The conclusion is limited to this mask, one sampling order, one
learning rate and a 512-step horizon, and it says nothing about full-model
precision changes. The confirmation set was not scored. The criterion is recorded in
the evaluation code, but version history alone cannot prove it was fixed before the
runs.

## In progress or preliminary (as of 2026-11-16)

Nothing in this section is a conclusion.

**Forgetting-repair Stage 2 (protocol frozen; training submitted, no results).**
Four arms on the full-schedule recipe, one seed: lower learning rate (3e-5); LR
1e-4 with 20% replay of a pool from which 15 windows were replaced after the
duplicate screen (the final pool is labelled REPLAY_CLEAN, with 12 development
documents still touched by a pool-level rule, counts only); LR 1e-4 with the
embedding frozen; and the last two combined. The 3,115-step schedule, evaluation
scripts and decision rules were committed before any Stage 2 output. Retention and
translation get separate labels and are never collapsed into one verdict: retention
is labelled repaired (family-robust or point-estimate only), partial or not
repaired, against a +0.10 bpc macro threshold; translation is labelled preserved,
degraded or inconclusive against a 2.0 chrF non-inferiority margin. Because that
margin is not resolvable at the held-out panel's size, the inconclusive label is
expected for any arm whose translation is not essentially equal to the pilot's. The held-out retention and translation sets are
opened once per locked arm, and no arm is selected on them. Known limits are stated
in the protocol: short documents are invisible to the overlap rule; Tibetan replay
windows repeat about 2.8-fold; some translation cells have 1 to 2 effective groups;
four arms get no multiplicity correction.

**Continuation of the 355.6M model on new V9 material (50M-token pilots).** Four
pilots continue from two parents (the 675M-token stable-phase checkpoint and the
750M-token checkpoint) for 50M tokens at a constant learning rate of 3e-5, either
on Latin material from V9 text families not used in the parents' training
(about 19.8% of the planned mixture) or on a replay-only control, to measure
retention and optimizer behavior before any larger continuation. A first attempt
did not finish (three arms timed out at a 100-minute cap sized from an older
throughput figure, because the new sampler ran at about 6.3 to 7.0k tokens per
second versus about 12 to 13k in the earlier runs, and
one was interrupted by a host restart) and left no checkpoints; the
sampler was replaced by a digest-identical faster version, with resume support and
a bitwise-determinism smoke test passed. Three of four arms have since completed
(50,003,968 tokens and 6,104 optimizer steps each, 4,168 to 4,234 seconds); the
fourth was paused for scheduling reasons and is queued to resume from its saved
checkpoint. No validation score has been computed for
any pilot checkpoint, so there is no preliminary quality result. Training-stream
loss is not reported.

**Fused-kernel parity study (protocol only).** A frozen protocol and CPU tests
(140 pass) cover adopting fused Triton kernels for RMSNorm, rotary embeddings and
SwiGLU (the open-source Liger Kernel library) behind a flag that is off by default,
so that parameters, state dictionaries and checkpoints keep the reference layout.
Before any GPU output, a revision added a null-perturbation control (the original
trainer started from slightly perturbed weights), tolerances derived from control
divergence with caps, real-GPU BF16 kernel checks, a freshly trained reference
instead of a historical one, equivalence margins against a noise floor, a
benchmark that includes short sequences, and separate correctness and performance
labels. No parity run has been performed, so nothing is known yet about whether
the kernels reproduce the trainer's behavior or save time on this hardware.

## Pre-300 CE Roman foundation and Forge Mini Stage-I diagnostics (2026-12-19 to 2026-12-20)

Separately from the translator track, I audited what dated pre-300 CE Latin and
Greek material is available for an ancient-only foundation model and ran
controlled Stage-I grounding and mechanistic interpretability probes on `Forge
Mini`, a 165.4M-parameter Looped-MoE Byte Hourglass (`100.4M` trainable weights
plus `65.0M` static Engram lookup weights, four recurrent global loops, 8-byte
patches). No checkpoint from these diagnostics was promoted; the frozen `B1`
checkpoint remains the baseline.

### Pre-300 CE candidate supply, V4 sample, and B1 contamination audit

An initial chronological inventory through 300 CE (V1) yielded 231.88 MB of
screened UTF-8 content (`29.06 MB` Latin, `202.82 MB` Greek) because line-length
and short-utterance filters discarded much verse and dramatic dialogue.
Structural passage recovery (V2) replayed canonical TEI block numbering and
short intact inscriptions without inferring speaker alternation, raising the
dated pre-300 CE core candidate supply to **255.37 MB** (`255,366,618` bytes):

| Dated pre-300 CE core supply | V1 bytes | V2 added bytes | Combined bytes |
|---|---:|---:|---:|
| Latin | 29,058,847 | 4,893,841 | **33,952,688** (33.95 MB) |
| Greek | 202,823,075 | 18,590,855 | **221,413,930** (221.41 MB) |
| **Total** | **231,881,922** | **23,484,696** | **255,366,618** (255.37 MB) |

- **Dialogue recovery check (Terence).** Across 795 canonical Terence
  exchanges, complete exchanges with both sides fully present rose from **4 to
  688** (direct answers with both sides fully present rose from 1 to 331 of
  383; distinct reply lines rose from 269 to 1,574 of 1,694).
- **V4 balanced reading sample (10 MB).** Applying narrower edition, length,
  deduplication, and B1 dev/test exclusion screens produced a **10,000,000-byte**
  balanced research sample (`7,000,000` Latin bytes across 20,782 units;
  `3,000,000` Greek bytes across 5,627 units; 80.4% Latin / 19.6% Greek by
  whitespace word count), with zero matches against B1 development/test IDs or
  development eight-word phrases.
- **Honest B1 historical cache audit (December 19).** Manual inspection of B1
  outputs surfaced an abbreviated Augustinian citation, *Abu Seid*, and
  Renaissance dialogue speaker labels. A byte-exact audit of the frozen B1
  Latin training cache (`50,517,737` content bytes) traced **1,779,852 bytes
  (3.52% of B1 Latin content, 1,017 documents)** to **three misrouted post-300
  CE Gutenberg books** that fell through to a default classical-Latin tier
  during earlier release ingestion: Augustine's *Confessions* with editorial
  notes (`pg33849`, 705,914 bytes), *Haririus Latinus* (`pg69275`, 489,787
  bytes), and Schottennius's 1566 *Colloquia* (`pg70713`, 584,151 bytes). B1 is
  kept as a frozen experimental baseline, and any claim that it is verified
  classical-only is withdrawn.

### Stage-I learning: fixed-template binding vs brittleness

Starting from frozen B1, a Stage-I Latin grounding curriculum trained disposable
students for 360 updates (65% programmatic Latin exercises across six relational
skills—location, number lookup, attribute, comparison, roles, and negation—plus
35% V4 authentic reading replay, 172,080 supervised positions). No external
translator generated the answer key.

| Arm (peak LR / seed) | Held-out answers / 576 | Complete swap groups / 144 | Rephrased / 576 (groups) | Correct new animal name / 336 | Latin reading checks / 8 | Greek reading checks / 5 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen B1 | 0 | 0 | 0 (0) | 0 | Reference | Reference |
| Original rate (2012) | **469 (81.4%)** | 69 | 17 (0) | **0** | 0 | 0 |
| Original rate (2013) | 451 (78.3%) | 53 | 22 (0) | **0** | 0 | 0 |
| Original rate (2014) | 467 (81.1%) | 65 | 25 (0) | **0** | 0 | 0 |
| One-third rate (2012) | 349 (60.6%) | 26 | 36 (0) | **0** | 0 | 5 |

The students learned to bind unseen pairings of familiar animals on fixed
templates (469/576 = **81.4%** in seed 2012, with 576/576 clean stops), but
three severe limits emerged:

1. **Zero transfer to rephrasing or new nouns.** Across all six runs (two
   learning rates × three batch orders), every student completed **0/144**
   swap-consistent groups under question rephrasing, fact reordering, or noun
   substitution. On the **336 prompts** requiring a replacement animal name,
   every run scored **0/336**—returning one of the six practiced names on
   336/336 prompts in seed 2012 (2,009 of 2,016 requests across all six runs).
2. **Reading-retention loss.** All six students missed all 8/8 Latin genre
   retention checks (`+0.03775` to `+0.05530` bpc on Latin against a `+0.015`
   upper-bound requirement). Lowering the learning rate protected Greek (5/5
   checks) without saving Latin.
3. **No reliable working-memory updating.** Follow-up two-speaker and
   state-change controls confirmed that even in a single-word setting, the
   earlier students returned **0/192** reserved words verbatim.

### `DynamicInductionFusion(4, 6)` copying relay and the `<8`-byte Hourglass blind spot

Diagnostic replay of the single-word errors revealed a sharp structural clue:
although earlier students returned 0/192 complete reserved words, once supplied
with the first four correct letters their top-ranked next byte was right on
**296/296** remaining positions—exactly matching the 296 opportunities where
`Forge Mini`'s `DynamicInductionFusion(4, 6)` module (looking back up to 512
bytes for exact 4- and 6-byte suffix matches) could fire.

A dedicated single-word copying lesson (`24` held-out noun families, `96`
prompts per format) with inference-time induction ablation isolated this relay:

- **Repeated lead-in cue (`96/96 → 0/96`):** Repeating the Latin lead-in before
  the answer enabled an immediate 4- and 6-byte suffix match. Both the 360-step
  joint student and a local-only student (updating only the 7.9M local
  encoder/decoder/induction weights) scored **96/96** with induction enabled
  and collapsed to **0/96** when `DynamicInductionFusion` was disabled.
- **Four-letter prefix threshold (`36/88 → 88/88`):** On the 22 held-out
  families with words of at least five letters (`88` ordinary unaided prompts
  per prefix length), free completion jumped abruptly at four supplied letters:

| Checkpoint & induction | 0 letters | 1 letter | 2 letters | 3 letters | 4 letters |
|---|---:|---:|---:|---:|---:|
| Joint student, induction on | **36/88** | 38/88 | 44/88 | 46/88 | **88/88** |
| Joint student, induction off | 9/88 | 11/88 | 11/88 | 11/88 | 14/88 |
| Local-only student, induction on | 2/88 | 4/88 | 20/88 | 33/88 | **88/88** |
| Local-only student, induction off | 0/88 | 0/88 | 0/88 | 0/88 | 0/88 |

- **Unaided retrieval vs reading tradeoff.** Without the lead-in cue, the joint
  student reached 40/96 ordinary (29/96 rephrased) while passing only 6/13
  reading checks. Freezing the local decoder (`37/96`, 7/13 reading), freezing
  input + decoder (`13/96`, 6/13 reading), and sweeping 30- and 120-update
  schedules did not achieve independent copying and 13/13 reading retention
  simultaneously.
- **Hourglass `<8`-byte final-patch causal blind spot.** Because the Byte
  Hourglass shifts global patch outputs by one 8-byte patch, the local decoder
  at the final byte of a prompt receives the *preceding* completed patch. In 4
  of 12 template-by-name combinations where the final question word, `?`, and
  newline remain inside an incomplete `<8`-byte patch, the global trunk cannot
  supply that final word to the first answer byte (only the local path sees
  it). Appending extra trailing delimiters at inference to force patch closure
  disrupted the learned prompt format (dropping the frozen-decoder student from
  37/96 to 0/96 with two newlines).

### Causal activation-swapping proof of looped reinjection

To locate where unaided first-letter retrieval lives in the 4-loop global trunk,
I constructed 128 matched minimal pairs differing only in the written Latin
word (yielding 118 pairs where the 360-update joint student predicted both
original first letters correctly). Linear probes showed that even frozen B1
already encodes the first letter strongly after the global prelude (`253/256`;
`220/256` at normalized global output) despite emitting `0/256` lowercase first
letters—meaning instruction primarily changes readout rather than creating the
signal from scratch.

A controlled 8-way factorial activation swap after each of the four recurrent
loops independently swapped (1) the question patch supplying the first answer
byte, (2) all other recurrent patches, and (3) the prelude state (`h0`) added
back into later passes through the learned reinjection gate. Counts below are
pairs out of 118 where **both** directions flipped to the donor word's first
letter:

| Signals swapped from donor word | After Loop 1 | After Loop 2 | After Loop 3 | After Loop 4 |
|---|---:|---:|---:|---:|
| None | 0 | 0 | 0 | 0 |
| Question patch alone | **0** | 8 | 87 | 108 |
| All recurrent patches (keeping recipient `h0`) | **0** | 33 | 109 | 118 |
| Reinjected prelude `h0` alone | 67 | 7 | 0 | 0 |
| Question patch + reinjected prelude `h0` | **115** | 116 | 114 | 108 |
| All three | 118 | 118 | 118 | 118 |

Swapping the question patch alone after Loop 1 flipped **0/118** pairs (leaving
221/256 predictions on the recipient's own letter), and even swapping *all*
recurrent patches while preserving the recipient's reinjected `h0` still
flipped **0/118** after Loop 1. Swapping the question patch *together with* the
reinjected `h0` flipped **115/118** pairs immediately after Loop 1. This
causally establishes that `Forge Mini`'s looped reinjection gate actively
recovers early prelude impressions across recurrent passes rather than acting
as a passive residual.

## Pure-ancient Wave 1 tool use, Forge V12 loop emergence, and E08 atomic-digit SFT (2026-12-21 to 2026-12-28)

Between December 21 and 28 I consolidated educational data packing, training,
and zero-overlap evaluation into a single pipeline and ran two linked studies
on an 8 GB RTX 4060 Ti while `Forge V12` pretraining continued uninterrupted on
the 32 GB R9700: (1) pure-ancient Wave 1 Latin `<actus>` tool use against
matched reading and disposable bilingual controls on `Forge Mini` (`165.4M`),
and (2) five-milestone internal loop probing plus controlled `selective_backbone`
post-training (`v4 → v7` vs an equal-byte continued-pretraining control) on
`Forge V12` (`775.2M`).

### Pure-ancient Wave 1 Roman tool use vs bilingual and reading controls

All `Forge Mini` runs below forked from the immutable `B1` Greco-Roman base
checkpoint (`0%` English pretraining), kept `B1` untouched, scaled the dense
Coda learning rate by `coda_lr_scale = 0.5` to protect reading retention, and
measured delivered exposure in loss-bearing supervised target bytes (`1 MB` =
`1,000,000` supervised byte positions):

| `Forge Mini` (`165.4M`) arm | Delivered targets | English leaks | Reading genres / 13 | Latin / Greek mean ΔBPC ↓ | Instruction dev BPB ↓ | Greedy repeats ↓ | `<actus>` parse & exact `opus` | `<actus>` exact fields | English CF both-halves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen `B1` baseline | 0 | 0 | 13 / 13 | Reference | 3.0252 *(Lat)* | 15 / 32 | 0.0% | 0.0% | — |
| `3 MB` ordinary-reading control | 3.0 MB | 0 | 12 / 13 | −0.0353 / −0.0067 | 3.9386 *(bi)* | 1 / 24 *(Lat)* | — | — | 0.0% |
| `1 → 9 MB` disposable bilingual control (`9 MB`) | 9.0 MB | Quarantined | 10 / 13 | −0.0012 / −0.0015 | 2.1740 *(bi)* | 7 / 24 *(sampled)* | — | — | **0.0%** |
| Wave 1 `<actus>` `v1` (`7.5 MB`, 224-B eval cap) | 7.5 MB | **0** | 11 / 13 | **−0.0077 / −0.0011** | **0.2438** | **1 / 32** | 68.8% *(71.9% @ 5 MB)* | 34.4% | — |
| **Wave 1 `<actus>` `v2` (`mini_wave1_actus_v2`, `6 / 9 MB`)** | **6.0 / 9.0 MB** | **0** | **12 / 13** | **−0.0077 / −0.0011** *(kept)* | **0.2931** | **1 / 32** | **93.8%** | **43.8%** *(@ 6 MB)* | — |

Three controls clarify what the 165M pure-ancient model learned and where it
hit an architectural ceiling:

- **Ordinary reading explains the earlier mechanical-drill BPC gain.** An
  earlier `1 MB` mechanical span-extraction run had improved Latin reading by
  `−0.0368` BPC while scoring `0/48` on exact passage extraction. Running a
  matched `3 MB` ordinary-reading control (`0.19` GPU-hours) reproduced
  **−0.0353 Latin / −0.0067 Greek ΔBPC** (`12/13` genres) with **0%
  comprehension**, confirming that the reading gain came from learning-rate
  cooldown plus authentic replay rather than extraction drills.
- **Zero English pretraining blocks late bilingual counterfactuals on `B1`.**
  In an isolated disposable bilingual experiment (`1 → 3 → 9 MB`, `1.09`
  GPU-hours at `9 MB`, strictly excluded from Wave 1 after dropping 100% of
  mechanical span-copying), instruction `dev_bpb` fell monotonically from
  `3.94 → 2.78 → 2.41 → 2.17` and 24-pair Latin follow-up choice rose from
  `5/24` to `8/24` while keeping mean Latin and Greek BPC slightly below `B1`
  (`−0.0012 / −0.0015`). Because `B1` had **0% English pretraining**, however,
  `2.17` dev BPB remained far too high for compositional English generation,
  scoring **0.0%** on English counterfactual both-halves (`6.7%` subject/object).
- **Pure-ancient Wave 1 `<actus>` (`mini_wave1_actus_v2`) reached 93.8% tool
  parse and selection.** Keeping Wave 1 strictly ancient-only (`0` English
  document leaks, `65%` attested Latin/Greek dialogue + `mvi_lat` +
  runtime-verified Latin `<actus>` trajectories across `quaere`, `lege`, `nota`,
  `computa`, `emenda`, and `exsequere` with 1-bump error recovery, plus `35%`
  stratified `70/30` Latin/Greek reading replay), the initial `7.5 MB` run
  improved mean reading BPC on both Latin (`−0.0077`) and Greek (`−0.0011`) and
  cut greedy repeats from `15/32` to `1/32`, while raw trace auditing exposed a
  224-byte evaluation truncation clipping `</actus>` and unassisted 3-digit
  arithmetic guesses inside `<cogitatio>`. Chaining **`lege → computa → emenda
  → exsequere`** so the Roman model delegates arithmetic to `computa` and
  raising the evaluation cap to 260 bytes (`mini_wave1_actus_v2`, `6 MB` / `9
  MB`) lifted held-out **`<actus>` parse rate and exact `opus` tool match to
  93.8%**, lifted **exact argument fields to 43.8%** at `6 MB`, retained
  **12/13 reading genres**, and held greedy repeats at **1/32** (`dev_bpb
  0.2931`).

### Cross-scale byte-distance copying probe (20 to 180 intervening bytes)

Why did exact argument field copying on `165.4M` `Forge Mini` plateau at
`43.8%` even when `<actus>` syntax and tool choice reached `93.8%`? I ran a
controlled **byte-distance copying probe** requiring exact span retrieval across
**20, 45, 90, and 180 intervening bytes** (`228.5` mean actual intervening
bytes at the `180+ B` tier) without an adjacent repeated 4-byte lead-in cue:

| Model & scale | 20 B | 45 B | 90 B | 180+ B (`228.5` B mean) | Interpretation |
|---|---:|---:|---:|---:|---|
| `Forge Mini` (`165.4M`, `B1` / `<actus>` `v4`) | **0 / 8** | **0 / 8** | **0 / 8** | **0 / 8** | Short local-window copy bottleneck without adjacent 4-byte induction cue |
| `Forge V12` (`775.2M`, raw `20.97 GB` zero-shot) | 5 / 8 | 4 / 8 | 1 / 8 | 0 / 8 | Emergent short-range zero-shot copy, decaying past ~45 B |
| **`Forge V12` (`775.2M`, post-SFT `v4` / `v6`)** | **7 / 8** | **7 / 8** | **7 / 8** | **7 / 8 (87.5%)** | Distance-flat cross-patch retrieval out to `228.5` mean bytes |

This contrast separated capacity limits from curriculum design: `165.4M` `Forge
Mini` is bottlenecked on un-cued multi-patch byte copying across `20–180 B`,
whereas `775.2M` `Forge V12` unlocks a flat **7/8 (87.5%)** out to `180+ B` as
soon as supervised post-training teaches the readout format. I therefore shifted
compositional and numerical curriculum de-risking to `Forge V12` in English
first, prior to distilling verified capabilities back into `Forge Mini`.

### Forge V12 five-milestone E0 emergence and internal loop probes (0.40 to 20.97 GB)

`Forge V12` (`775.2M` total parameters) pairs a **270.1M-parameter recurrent
Byte-Hourglass Sparse MoE backbone**—one dense prelude block, four shared MoE
blocks (`d = 1024`, 16 routed + 1 shared expert, top-2 routing) cycled across
`R = 4` recurrent passes with `IterAdaLN` and gated prelude reinjection, one
dense Coda block, `E08` causal whitespace/newline/EOS boundary patching (`max_k
= 8`), and `E09` 4-/6-byte `DynamicInductionFusion`—with a **502.9M-parameter
multi-tier static Sparse Engram** updated via `RowSparseAdamW`.

Scoring all five WSD-cooled pretraining milestones from `0.40 GB` to `20.97 GB`
of FineWeb-Edu (`2.92` GPU-hours) across inference recurrence depths `R ∈ {1, 2,
3, 4, 6, 8}` and running causal boundary-anchored **Linear Ridge + 2-Layer MLP**
internal loop probes (`50` group-disjoint counterfactual families per suite
across Loops 1–4 `pre_coda`, `post_coda_rmsnorm`, and `out_norm`) revealed both
steady depth utilization and a specific representational absence:

| Pretraining milestone | FineWeb-Edu 64-doc BPB (`R = 1 / 2 / 3 / 4 / 6 / 8`) | `Δ(R = 1 → 4)` | Zero-shot copy (`20 / 45 / 90 / 180 B`, `R = 4`) | 48-B 4-gram loops | Loop 4 `comparative_quantity` (Linear / MLP) |
|---|---|---:|---|---:|---:|
| `0.40 GB` (`step 24,414`) | `1.3111 / 1.2816 / 1.2778 / 1.2772 / 1.2777 / 1.2801` | −0.0339 | `0/8 · 0/8 · 0/8 · 0/8` | 70.0% | 56.0% / 63.0% |
| `2.10 GB` (`step 128,000`) | `1.1503 / 1.1208 / 1.1150 / 1.1135 / 1.1143 / 1.1159` | −0.0369 | `3/8 · 3/8 · 1/8 · 0/8` | 6.2% | 57.0% / 75.0% |
| `5.24 GB` (`step 320,000`) | `1.1173 / 1.0910 / 1.0858 / 1.0855 / 1.0866 / 1.0888` | −0.0318 | `2/8 · 2/8 · 2/8 · 2/8` | 7.5% | 60.0% / 63.0% |
| `10.49 GB` (`step 640,000`) | `1.0990 / 1.0729 / 1.0685 / 1.0683 / 1.0702 / 1.0725` | −0.0307 | `1/8 · 1/8 · 0/8 · 1/8` | **0.0%** | 57.0% / 62.0% |
| `20.97 GB` (`step 1,280,000`) | `1.0906 / 1.0659 / 1.0625 / 1.0618 / 1.0628 / 1.0649` | −0.0288 | `5/8 · 4/8 · 1/8 · 0/8` | **0.0%** | 58.0% / 67.0% |

- **Monotonic recurrence gain and loop elimination.** Held-out FineWeb-Edu BPB
  dropped across every exposure milestone (`1.2772 → 1.1135 → 1.0855 → 1.0683
  → 1.0618` at trained depth `R = 4`), with recurrent passes `R = 1 → 4`
  contributing `−0.0288` to `−0.0369` BPB at every scale and `R = 6, 8`
  extrapolating smoothly without collapse. Open-ended 48-byte 4-gram repetition
  loops fell from `70.0%` at `0.40 GB` to **0.0%** by `10.49 GB`.
- **What next-byte pretraining encodes vs omits.** Across all five milestones,
  group-disjoint probes hit **100.0% / 100.0% (Linear / MLP)** separability
  from **Loop 1 onward** on `individual_quantity_magnitude`,
  `semantic_role_direction` (active vs passive), `negation_polarity`, and
  `morphological_number`, plus **70.0% / 86.0%** (`post_coda` at `20.97 GB`) on
  `evidence_response_conflict`. In sharp contrast, pairwise
  **`comparative_quantity`** (`sign(q_1 - q_2)`) stayed near chance across
  52× scaling—measuring **54.0% / 67.0%** (Linear / MLP) at
  `post_coda_rmsnorm` at `20.97 GB` (`0.0%` / `3.3%` behavioral counterfactual
  both-halves), matching the same operand-without-comparison gap previously
  observed on `165M` `Forge Mini` (`54.5–57.0%`). Raw next-byte pretraining up
  to `21 GB` cleanly represents each individual number without spontaneously
  forming a linear pairwise comparison circuit.

### Controlled selective-backbone SFT (v4 to v7) vs equal-byte continued pretraining

![Forge V12 post-Coda comparative_quantity linear probe accuracy and sealed MVI gates passed across Raw 20.97 GB, +40 MB FineWeb CPT, v6 (30 MB), and v7 Atomic-Digit (30 MB).](docs/loop_probes_v12.svg)

To test whether pairwise comparison and multi-step relational reasoning can be
constructed without touching `Forge V12`'s associative memory or routed experts,
I forked the `20.97 GB` checkpoint in **`selective_backbone` mode**—training
only **64.55M** FP32 shared-backbone parameters while keeping **710.69M** BF16
parameters (the 502.9M Sparse Engram plus all routed MoE experts) frozen and
checksum-verified, with **16% FineWeb-Edu replay** (`~3.3 GiB` peak VRAM on RTX
4060 Ti). Every SFT arm was compared against both the raw `20.97 GB` base and a
matched **`+40.00 MB` equal-byte FineWeb-only continued-pretraining (`CPT`)
control** on two zero-overlap evaluations: (1) a **10-gate sealed Minimum
Viable Intelligence (`MVI`)** free-generation suite (zero entity, object,
number-band, or template overlap) and (2) an independently authored **96-item
(`16`-pair × 6-suite) unseen-template holdout**:

| Independent metric | Raw `20.97 GB` | `+40 MB` FineWeb CPT | `v4` (`50 MB`) | `v5` (`30 MB`) | `v6` (`30 MB`) | `v7` (`20 MB`) | **`v7` atomic-digit (`30 MB`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unseen-template holdout (`n = 96`, 0 overlap)** | — | **1.0%** *(0/16 pairs)* | 41.7% *(8/16)* | 57.3% *(12/16)* | **60.4%** *(12/16)* | 55.2% *(9/16)* | **52.1%** *(10/16)* |
| ↳ Role contrast / Question-before-context | — | 0.0% / 0.0% | **100.0%** / 31.2% | 93.8% / 68.8% | **100.0%** / 68.8% *(81.2% @ 40M)* | **100.0% / 93.8%** | **100.0% / 87.5%** |
| ↳ Compare contrast / Distractor invariance | — | 0.0% / 0.0% | 31.2% / 56.2% | 62.5% / 62.5% | **75.0% / 81.2%** | 37.5% / 62.5% | 43.8% / 43.8% |
| Sealed `MVI` — Valid UTF-8 / Clean stop *(≥99 / ≥95%)* | 100 / 20.0% | 100 / 20.4% | **100 / 100%** | **100 / 100%** | **100 / 100%** | **100 / 98.8%** | **100 / 100%** |
| Sealed `MVI` — Fact / Role / Negation *(≥90 / ≥90 / ≥85%)* | 30 / 30 / 0% | 60 / 50 / 0% | **100 / 100 / 100%** | **100 / 100 / 100%** | **100 / 100 / 100%** | **100 / 100 / 100%** | **100 / 100 / 100%** |
| Sealed `MVI` — Freeform *(≥70%)* / **CF both-halves *(≥75%)*** | 0 / 3.3% | 0 / 13.3% | **87.5%** / 66.7% | **95.0%** / 73.3% | **100%** / 66.7% | **90.0% / 80.0%** | **100% / 80.0%** |
| Sealed `MVI` — **Two-step *(≥70%)* (`e2_inv` / `trans` / `2st`)** | 0% *(0/0/0)* | 2.5% *(0/10/0)* | 30.0% | 15.0% *(0/0/30)* | 52.5% *(5/100/100)* | 60.0% *(35/100/70)* | **80.0%** *(**70 / 100 / 80%**)* |
| Sealed `MVI` — Quantity *(≥85%, pairs)* / Irrel. premise *(≥85%)* | 0% / 0% | 5.0% / 20.0% | 50% / 5% | 55% / 0% | 50% *(0/20)* / 0% | **70%** *(8/20)* / 30% | **70.0%** *(8/20)* / **40.0%** |
| **Sealed `MVI` gates passed (of 10)** | **1 / 10** | **1 / 10** | **6 / 10** | **6 / 10** | **5 / 10** *(6/10 @ 10M)* | **7 / 10** | **8 / 10** |
| **FineWeb-Edu 64-doc retention BPB ↓** | **1.0618** | **1.0713** | 1.0925 | 1.0961 | 1.0963 | 1.0940 | **1.0916** *(best SFT)* |

*(An earlier `8 → 20 → 50 MB` pilot on the `10.49 GB` milestone showed that
diluting programmatic `MVI` drills from `1.15%` to `0.45%` under repetitive
conversation templates dropped negation from `100% → 50%` and counterfactual
both-halves from `66.7% → 28.3%`; all `20.97 GB` runs above capped template
share and kept replay at `16%`.)*

Each step from `v4` to `v7` followed a specific mechanistic failure diagnosis:

1. **Equal-byte `+40 MB` FineWeb CPT control (`1/10` MVI, `0.0 pp` probe gain).**
   Training the exact same `64.55M` backbone weights on `40.00 MB` of
   FineWeb-Edu (`2.2` GPU-hours) kept retention tight (`1.0713` BPB) but scored
   **1/10** on sealed `MVI`, **1.0% (`0/16` contrast pairs)** on the 96-item
   unseen-template holdout, and **54.0% / 65.0%** on post-Coda
   `comparative_quantity` probes (**0.0 pp** linear change).
2. **Breaking positional shortcuts (`v4`) and lifting template transfer
   (`v5–v6`).** On `20.97 GB`, `v4` (`50 MB`, `9.54` GPU-hours) broke an earlier
   `v3` (`30 MB`, `4/10` MVI) Loop-2 second-entity shortcut, reaching **100%
   active and passive role binding**, **100% clean termination** across `48–384
   B` (`0.0%` 4-gram loops), and **6/10** `MVI` gates. Adding concise worked
   comparisons, question-before-context orderings, and abstract base-10 drills
   in `v5–v6` (`30–40 MB`) raised the zero-overlap unseen-template holdout from
   **41.7% → 60.4%** (`12/16` contrast pairs; `100%` role contrast, `81.2%`
   distractor invariance, and `81.2%` question-before-context at `40 MB`) and
   3-way transitivity (`e2_trans`) to **100%**. Yet `v6` stalled at `5/10` MVI
   gates (`50.0%` quantity comparisons with `0/20` counterfactual pairs
   both-correct, and `5.0%` on unseen multi-digit carry addition `e2_inv`).
3. **Why `v6` failed on unseen numbers: operator bias + `E08` multi-digit patch
   hashing.** Inspecting raw `v6` errors exposed two exact causes: (a) the
   abstract base-10 drill generator had a **62.7% `<` operator imbalance**
   across the held-out `[31..58]` and `[145..220]` bands, biasing uncertain
   comparisons toward `<`, and (b) `Forge V12`'s **`E08` causal whitespace
   patcher** groups contiguous multi-digit integers (`"36"`, `"160"`) into
   single multi-byte patches with unseen `PatchEngram` hashes, hiding
   column-wise place value from the recurrent global trunk.
4. **`v7` (`30.00 MB`, `7.7` GPU-hours) — `E08`-aligned atomic-digit
   scratchpads (`8/10` MVI, `14×` carry jump, `+33.0 pp` linear probe).**
   Formatting multi-digit scratchpads as whitespace-separated 1-byte `E08`
   atomic digit patches (for example, `"3 6 vs 3 2: 2d, 3=3 6>2, so Nora."` and
   column addition `"3+7=10, 5+0+1=6, 1+0+0=1 -> 160."`) with bijective
   **49.96% `<` / 50.04% `>`** operator parity passed **8/10 sealed `MVI`
   targets** (`6/10` at `10 MB` → `7/10` at `20 MB` → **8/10** at `30 MB`).
   Counterfactual both-halves cleared its gate at **80.0%** (target `≥75%`),
   two-step relational reasoning cleared its gate at **80.0%** (target `≥70%`),
   **unseen multi-digit carry addition (`e2_inv`) jumped 14× from 5.0% to
   70.0%** (`14/20`, including `10/10` on 2-digit carries) alongside **100.0%**
   3-way transitivity, quantity comparisons rose from `50.0%` (`0/20` pairs) to
   **70.0%** (`8/20` pairs, with **39/40 = 97.5% digit-inequality accuracy** in
   the generated scratchpad), irrelevant-premise invariance rose from `0.0%` to
   **40.0%**, and FineWeb-Edu retention reached **1.0916 BPB** (lowest drift of
   any SFT run).

Re-running the identical 50-family causal internal loop probes across the
post-`20.97 GB` checkpoints (`0.65` GPU-hours) confirmed that structured SFT—and
not continued pretraining—physically constructed a linear comparison circuit
across the recurrent loops and Coda:

| Checkpoint (`n = 50` counterfactual families) | Loop 1 (`Ridge / MLP`) | Loop 2 `pre_coda` | Loop 3 `pre_coda` | Loop 4 `pre_coda` | **`post_coda_rmsnorm` (`Ridge / MLP`)** | `evidence_conflict` `post_coda` |
|---|---:|---:|---:|---:|---:|---:|
| Raw `20.97 GB` base | `50.0% / 55.0%` | `53.0% / 62.0%` | `56.0% / 60.0%` | `55.0% / 68.0%` | `54.0% / 67.0%` | `70.0% / 86.0%` |
| `+40 MB` FineWeb CPT control | `55.0% / 68.0%` | `57.0% / 65.0%` | `53.0% / 68.0%` | `53.0% / 70.0%` | `54.0% / 65.0%` | `70.0% / 90.0%` |
| `v6` whole-number SFT (`30 MB`) | `56.0% / 69.0%` | `60.0% / 72.0%` | `66.0% / 75.0%` | `69.0% / 77.0%` | **85.0% / 85.0%** | `70.0% / 89.0%` |
| `v6` whole-number SFT (`40 MB`) | `54.0% / 72.0%` | `55.0% / 68.0%` | `59.0% / 71.0%` | `58.0% / 75.0%` | **85.0% / 86.0%** | `70.0% / 88.0%` |
| **`v7` atomic-digit SFT (`30 MB`)** | **59.0% / 80.0%** | **64.0% / 76.0%** | **68.0% / 79.0%** | **71.0% / 78.0%** | **87.0% / 86.0%** | **70.0% / 91.0%** |

On `v7` (`30 MB`), linear ridge separability on `comparative_quantity` rose
**+33.0 percentage points** at `post_coda_rmsnorm` (**54.0% → 87.0%**) and
**+16.0 points** inside the recurrent trunk at Loop 4 `pre_coda` (**55.0% →
71.0%**, with Loop 1 MLP jumping **55.0% → 80.0%**), even though `710.69M` of
`775.2M` parameters remained frozen.

**Honest diagnosis of `v7`'s remaining two gates and next steps.** Auditing raw
`v7` outputs showed that **39 of 40 (`97.5%`)** sealed quantity-comparison
scratchpads wrote the exact right place-value inequality (`3d, 1=1 6>5`), yet 9
of those 39 mapped the inequality to the wrong entity name at the final token:

1. **Implicit `(> / <) × (more / fewer)` entity-slot binding** after 3-digit
   scratchpads, plus unsplit 3-digit prompt operands prior to column addition
   in `e2_inv` and `e2_twostep`.
2. **Closed 64-name training lexicon priors**, which occasionally substituted a
   practiced name sharing the same initial letter for an unseen test name
   (`Owen → Oscar`, `Orson → Orce`).

A surgical `30.00 MB` `v8` curriculum addresses both mechanisms directly with
explicit `max=p1:` / `min=p2:` slot pointers, left-to-right operand digit
unpacking before column math, and a uniform 520-name (`20` per initial `A–Z`)
open-vocabulary pool (`50.13% < / 49.87% >` packed parity). Meanwhile, the
background `Forge V12` pretraining run is approaching its `30.00 GB`
single-distribution FineWeb-Edu milestone, where a matched `30 → 31 GB` control
vs mixed A/B pilot will gate the final **`30 → 40 GB` Stage-2 pretraining
continuation** across **14 human-authored open-licensed domains** (open
textbooks, literature and drama, mathematics, permissive code, STEM papers,
philosophy and humanities critiques, and judicial/parliamentary debate; `0%`
synthetic or closed-model prose, 13-gram decontaminated against all evaluation
suites).
