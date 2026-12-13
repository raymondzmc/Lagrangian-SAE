# Pythia tests: stage 3 of the plan of 2026-11-14

Date: 2026-11-15. Plan: `plans/archive/2026-11-14-threshold-controller-and-free-gate.md`. Rules as fixed before the runs:
`src/lsae/experiments/controller.py` (3a) and `src/lsae/experiments/finetune.py` (3b). Stage 2 and the averaging rule
are in `reports/archive/2026-11-15-controller-stages-1-2.md`.

## 1. Outcome

- 3a (exploratory; "report a difference only if it holds in every seed"): at k = 128 the global threshold is level
  with BatchTopK (explained variance +0.0001 in every seed) and ships within 1% of k. The warm start with
  per-latent thresholds is ahead of BatchTopK in every seed, by 0.0012 to 0.0015 of explained variance and 3.7%
  of loss increase, inside the margins.
- 3b fails its rule ("at matched L0, KC's loss increase is more than 5% below KA's and KB's in every seed at both
  budgets"). The free gate is under both controls in all six cells, but by 0.6% to 8.8%, and past 5% against both in
  none. Stage 1's recorded prediction, from a price spread of 1.8 to 2.4, was a fail. Stages 4c and 5b, which the
  plan runs only if 3b passes, are not run.
- The implementation check passes: the fine-tune against the model's output lowers BatchTopK's loss increase by
  39% at k = 16 and 32% at k = 64 relative to the same fine-tune on the error alone, in every seed.

## 2. What was run

Pythia-70M, block 2, 4,096 latents, 32 contexts a step, seeds 42, 0 and 1, rented RTX 4090s.

| Part | Runs | Configs | Commit |
|---|---|---|---|
| 3a: BatchTopK, `gthr-v2`, `warm-10+bw-0.03` at k = 128, 37.6M tokens | 9 | `configs/high-l0/` | 5ba2eb1 |
| 3b pilots: K0, KA, KB, KC at three rates, seed 0, k = 64, scored on validation rows | 12 | `configs/finetune-pilot/` | 5ba2eb1 (K0, KA), c062e7c (KB, KC) |
| 3b: the four arms at k = 16 and 64, 7.5M fresh tokens from the stage 2 dictionaries | 24 | `configs/finetune/` | b33828b |

`gthr-v2` ships the mean of its threshold over the last 5% of steps; the hybrid gate (KB, KC) ships the same mean
of its common scale.

## 3. Results

### 3a (`python scripts/tables.py high-l0`)

| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |
|---|---|---|---|---|---|---|---|---|---|
| BatchTopK-b32 | 128 | 3 | 127.80 ± 0.62 | 127.83 ± 0.05 | 0.9316 ± 0.0005 | 0.0744 ± 0.0009 | 0.0879 ± 0.0008 | 2.3% | 12.1% |
| gthr-v2-b32 | 128 | 3 | 127.56 ± 0.62 | 127.88 ± 0.06 | 0.9317 ± 0.0004 | 0.0741 ± 0.0008 | 0.0877 ± 0.0006 | 2.6% | 12.2% |
| warm-10+bw-0.03-b32 | 128 | 3 | 126.80 ± 1.74 | 127.78 ± 0.04 | 0.9330 ± 0.0004 | 0.0716 ± 0.0006 | 0.0851 ± 0.0005 | 0.6% | 12.2% |

Against BatchTopK at k = 128

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2-b32 | BatchTopK-b32 | 128 | +0.0001, +0.0001, +0.0001 | +0.0001 | -0.3% | 126.84, 127.84, 127.99 | yes | within both margins |
| warm-10+bw-0.03-b32 | BatchTopK-b32 | 128 | +0.0012, +0.0015, +0.0015 | +0.0014 | -3.7% | 124.80, 128.00, 127.60 | no | within both margins |

Readouts (decoder scores of arXiv 2508.16560, lower is better; sparse probing accuracy, mean over tasks)

| Run | Pairwise cosine | Projection score, n = latents / 8 | n = latents / 2 | Probe on 1 latent | 2 | 5 | Probe on the site |
|---|---|---|---|---|---|---|---|
| c3-BatchTopK-b32-k128-s0 | 0.03623 | 0.0513 | 0.0042 | 0.668 | 0.696 | 0.772 | 0.867 |
| c3-BatchTopK-b32-k128-s1 | 0.03635 | 0.0493 | 0.0034 | 0.655 | 0.693 | 0.773 | 0.867 |
| c3-BatchTopK-b32-k128-s42 | 0.03632 | 0.0503 | 0.0038 | 0.658 | 0.688 | 0.755 | 0.867 |
| c3-gthr-v2-b32-k128-s0 | 0.03622 | 0.0514 | 0.0042 | 0.668 | 0.697 | 0.774 | 0.867 |
| c3-gthr-v2-b32-k128-s1 | 0.03634 | 0.0494 | 0.0034 | 0.655 | 0.692 | 0.773 | 0.867 |
| c3-gthr-v2-b32-k128-s42 | 0.03631 | 0.0504 | 0.0038 | 0.666 | 0.690 | 0.749 | 0.867 |
| c3-warm-10+bw-0.03-b32-k128-s0 | 0.03655 | 0.0495 | 0.0036 | 0.683 | 0.714 | 0.764 | 0.867 |
| c3-warm-10+bw-0.03-b32-k128-s1 | 0.03656 | 0.0482 | 0.0036 | 0.684 | 0.721 | 0.784 | 0.867 |
| c3-warm-10+bw-0.03-b32-k128-s42 | 0.03647 | 0.0487 | 0.0036 | 0.662 | 0.692 | 0.762 | 0.867 |

At k = 128 the count's elasticity to the threshold is about 0.5, at the floor of the normalised step's clamp, and
the count scatters by 3% to 3.6% from step to step at 32 contexts; its mean over a segment of training is 128.0 to
128.1 and the shipped threshold lands within 0.9% of k.

On a single latent the warm start probes better than BatchTopK in every seed (by 0.004 to 0.029 of accuracy);
on five latents it does not (two seeds ahead, one behind). The decoder scores do not separate the arms.

### 3b pilots (`python scripts/tables.py finetune-pilot`)

| Pilot | L0 as trained | Matched loss increase (validation rows) | Matched explained variance | KL |
|---|---|---|---|---|
| ftp-K0-lr0.0002-k64-s0 | 63.87 | 0.1395 | 0.8968 | 0.1556 |
| ftp-K0-lr1e-05-k64-s0 | 63.99 | 0.1468 | 0.8939 | 0.1628 |
| ftp-K0-lr5e-05-k64-s0 | 63.88 | 0.1449 | 0.8946 | 0.1609 |
| ftp-KA-lr0.0002-k64-s0 | 63.94 | 0.0938 | 0.8846 | 0.1170 |
| ftp-KA-lr1e-05-k64-s0 | 64.04 | 0.1177 | 0.8917 | 0.1364 |
| ftp-KA-lr5e-05-k64-s0 | 64.03 | 0.1023 | 0.8898 | 0.1232 |
| ftp-KB-lr0.0002-k64-s0 | 64.19 | 0.0933 | 0.8855 | 0.1173 |
| ftp-KB-lr1e-05-k64-s0 | 64.24 | 0.1148 | 0.8930 | 0.1341 |
| ftp-KB-lr5e-05-k64-s0 | 64.29 | 0.0998 | 0.8910 | 0.1215 |
| ftp-KC-lr0.0002-k64-s0 | 64.08 | 0.0918 | 0.8852 | 0.1162 |
| ftp-KC-lr1e-05-k64-s0 | 64.24 | 0.1147 | 0.8930 | 0.1340 |
| ftp-KC-lr5e-05-k64-s0 | 64.32 | 0.0995 | 0.8910 | 0.1211 |

Rates chosen: {'K0': 0.0002, 'KA': 0.0002, 'KB': 0.0002, 'KC': 0.0002}

Every arm is best at the largest of the plan's three rates. The set was not extended.

### 3b (`python scripts/tables.py finetune`)

The dictionaries the fine-tunes start from, count-matched, before any fine-tune:

| Base | k | Explained variance | Loss increase |
|---|---|---|---|
| BatchTopK-b32 | 16 | 0.8296 | 0.3124 |
| BatchTopK-b32 | 64 | 0.8934 | 0.1525 |
| warm-10+bw-0.03-b32 | 16 | 0.8306 | 0.3114 |
| warm-10+bw-0.03-b32 | 64 | 0.8947 | 0.1497 |

| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |
|---|---|---|---|---|---|---|---|---|---|
| K0 | 16 | 3 | 15.99 ± 0.12 | 15.93 ± 0.01 | 0.8333 ± 0.0005 | 0.2984 ± 0.0069 | 0.3189 ± 0.0076 | 0.0% | 0.3% |
| K0 | 64 | 3 | 63.77 ± 0.02 | 63.94 ± 0.02 | 0.8968 ± 0.0001 | 0.1448 ± 0.0014 | 0.1602 ± 0.0012 | 0.0% | 2.5% |
| KA | 16 | 3 | 15.92 ± 0.06 | 15.95 ± 0.01 | 0.8166 ± 0.0005 | 0.1808 ± 0.0021 | 0.2151 ± 0.0026 | 0.1% | 0.3% |
| KA | 64 | 3 | 63.86 ± 0.20 | 63.92 ± 0.03 | 0.8840 ± 0.0007 | 0.0979 ± 0.0039 | 0.1215 ± 0.0040 | 0.1% | 2.3% |
| KB | 16 | 3 | 15.98 ± 0.08 | 15.95 ± 0.01 | 0.8171 ± 0.0006 | 0.1804 ± 0.0004 | 0.2143 ± 0.0017 | 0.3% | 0.2% |
| KB | 64 | 3 | 64.10 ± 0.34 | 63.93 ± 0.04 | 0.8845 ± 0.0011 | 0.0961 ± 0.0022 | 0.1205 ± 0.0027 | 0.1% | 1.9% |
| KC | 16 | 3 | 15.95 ± 0.07 | 15.94 ± 0.02 | 0.8168 ± 0.0009 | 0.1785 ± 0.0014 | 0.2124 ± 0.0027 | 0.3% | 0.2% |
| KC | 64 | 3 | 64.02 ± 0.22 | 63.92 ± 0.03 | 0.8848 ± 0.0009 | 0.0928 ± 0.0006 | 0.1179 ± 0.0009 | 0.1% | 1.9% |

Implementation check: KA beats K0 by more than the margin in every seed

| k | Seed | KC's loss increase against KA's | against KB's | More than 5% under both |
|---|---|---|---|---|
| 16 | 0 | -1.4% | -0.6% | no |
| 16 | 1 | -0.9% | -1.8% | no |
| 16 | 42 | -1.6% | -0.9% | no |
| 64 | 0 | -3.0% | -0.7% | no |
| 64 | 1 | -3.6% | -5.3% | no |
| 64 | 42 | -8.8% | -4.0% | no |

Stage 3b FAILS.

No run of KC has a larger share of dense latents than KA's run of the same seed and budget, so the plan's rerun
with a rank-2 adapter is not called for.

### What the numbers say

- A fine-tune on 20% more tokens against the model's output takes BatchTopK's loss increase from 0.312 to 0.181 at
  k = 16 and from 0.153 to 0.098 at k = 64 (36% to 42% lower than before the fine-tune, 32% to 39% lower than the same
  fine-tune on the error alone) and its explained variance down by 0.009 to 0.013. The other gates move alike.
- Per-latent thresholds add little to it. With the offsets frozen (KB) the warm-start dictionary ends where
  BatchTopK does (within 2%); with them free (KC) it ends 0.9% to 8.8% under BatchTopK, and the only cell past 5%
  against KA is one seed at k = 64.
- The offsets hardly move in 1,850 steps at this rate (their spread ended at 0.024 in log units in the pilot), and
  the best rate was at the edge of the range. Whether a higher rate, or a rate of their own for the offsets, would
  change the verdict was not tested.
- The budget is held through the fine-tune by the projection and the common scale: L0 as shipped is within 0.6% of
  k in the mean for KB and KC, with a spread across seeds of up to 0.5%.

## 4. What this means for the plan

- The unifying claim (a free gate uses a KL fine-tune better than a single cut) is not supported on this testbed
  under the rule set for it. The price proxy predicted this before the runs.
- The plan's dictionary leg stands as after stage 2: the global threshold ties BatchTopK, now at three budgets; the
  warm start with per-latent thresholds keeps a lead of about 0.001 that never reaches the margin.
- 4c and 5b drop out. Stage 4's budget no longer has to cover 4c.

## 5. Not run, and caveats

- 4c and 5b, by the plan's own condition. Neither was built.
- The pilots chose the largest rate for every arm; no rate above 2e-4 was tried.
- One seed, one budget chose the rates (the plan's design); the rate chosen at k = 64 was used at k = 16.
- KB and KC start from the warm-start dictionary and K0 and KA from BatchTopK's: the bases differ by 0.001 of
  explained variance before any fine-tune (table above).
- The hybrid pilots first failed in seconds on a fault of mine (the check that loads a base checkpoint did not know
  the averaging buffers added the same afternoon); fixed in c062e7c with a test, and rerun.
- Three rented machines were dropped during stages 3 to 5 (one slow, one whose GPU died, one overloaded by other
  tenants on which two reproducibility tests failed); their runs were moved, and no finished run was lost.
- 3a's readouts: sparse probing is a small implementation on two public sets, 500 texts to fit and 250 to score per
  class side; differences of a few points on one seed are within what resampling would move.

## 6. Next

Stages 4a, 4b and 5a are running at T1's scale and on the cross-layer setup. The final report follows them.
