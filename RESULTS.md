# Earlier experiments in retrieval and language modeling

[Project overview](README.md) · [Translation studies](TRANSLATION.md) · [CPU examples](SETUP.md)

This archive covers November 2026. The final section records what was still
open on November 16. The training and retrieval examples use generated data.
Reproducing these measurements requires the original inputs and checkpoints.

**How to read the training curves.** Later checks found that training and
validation shared passages and that keeping weights in BF16 hurt training.
Treat the original loss curves as historical measurements. The effect of
progressive growth on unseen works with FP32 weights remains untested.

- [Retrieval pilot](#retrieval-pilot) and [GPU throughput](#cuda-and-rocm-microbatch-comparison)
- [Tokenizer and training curves](#tokenizer-and-training) and [follow-up audits](#later-findings-that-qualify-the-results-above-2026-11-08)
- [Family-based splits](#data-release-v9-and-the-validation-overlap-repair-2026-11-08) and [the 355.6M-parameter model](#a-3556m-parameter-run-and-full-validation-scoring-2026-11-10-to-2026-11-12)
- [Fine-tuning](#sft-pilot-translation-gains-and-loss-of-language-model-quality-2026-11-14) and [retention experiments](#sft-forgetting-repair-stages-0-and-1-2026-11-14-to-2026-11-16)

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
