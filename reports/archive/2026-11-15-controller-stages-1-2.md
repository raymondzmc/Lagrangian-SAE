# Threshold controller: stages 1 and 2 of the plan of 2026-11-14

Date: 2026-11-15. The plan is `plans/archive/2026-11-14-threshold-controller-and-free-gate.md`; stage 2's runs and the rule
they are read by are in `src/lsae/experiments/controller.py`, committed before the runs. This report is where the
plan says to stop: stages 3 to 5 have not been started.

## 1. Outcome

Update, 2026-11-15 18:10 UTC: read at the threshold that ships, as the lead author directed after seeing what
follows, stage 2 passes in all six cells (addendum at the end). The first reading is kept below as it was written.

Stage 2 fails by its rule as it was fixed before the runs, on one of the rule's two clauses.

- "gthr-v2 is within both margins of BatchTopK in all six cells": met. At 8, 32 and 128 contexts a step and at both
  budgets its explained variance is within 0.0001 of BatchTopK's in the mean, and its loss increase between 1.2%
  lower and 2.7% higher (margins: 0.005 and 5%).
- "with realised L0 within 1% of k", read beforehand as the new controller's L0 as trained, in every seed: not met
  at 8 and 32 contexts. Eight of those twelve runs end more than 1% from k (the furthest 2.6%); all six runs at 128
  contexts are within 0.4%. The mean over seeds is within 0.5% of k in every cell.

The plan's branch for this case is "fails at 8 or 32 contexts": one retry with an adaptive hand-over, then stop and
report. The retry was not run, and that is a departure: the hand-over is not where the miss comes from (section 3,
"Where the miss comes from"), and an adaptive hand-over would have handed over earlier, not differently. The lead
author decides what the retry should be, or whether the clause as read here is the one meant.

## 2. What was run

Pythia-70M, residual stream entering block 2, 4,096 latents, 37.6M tokens unless marked short, k = 16 and 64, seeds
42, 0 and 1, two rented RTX 4090s, commit d3fee38, `configs/controller/` (102 runs, all finished).

| Part | Arms | Contexts a step | Runs |
|---|---|---|---|
| 2.1 | the screen's fixed step at 0.03 a step (`gthr-0.03-perstep`) | 128 | 6 |
| 2.1 | BatchTopK and the fixed step for 2,312 steps, step for step as the sweep's 128-context runs (`-short`) | 8, 32 | 24 |
| 2.1 | `warm-10+bw-0.03` | 8, 128 | 12 |
| 2.2 | `gthr-v2`: normalised step (gain 0.2) after a BatchTopK hand-over of 10% of the steps | 8, 32, 128 | 18 |
| 2.2 | the normalised step without the hand-over, started at the first batch's exact cut (`gthr-A-cut`) | 128 | 6 |
| 2.3 | `gthr-v2` at gains 0.05 and 0.5 | 32 | 12 |
| added | BatchTopK in every cell; `warm-10+bw-0.03` at 32 contexts (checkpoints and the new log) | 8, 32, 128 | 24 |

Every run is scored twice: as trained, and with the common scale of its gate solved on 2,000 validation contexts so
that L0 = k (count-matched). Comparisons are on the count-matched scores, paired by seed. Stage 1's reads are made
on these runs' checkpoints and on the earlier sweep's logs.

## 3. Results

### Stage 2: every arm (`python scripts/tables.py controller`)

Scores are count-matched (the gate's common scale solved on validation rows so that L0 = k); L0 as trained is beside them.

| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |
|---|---|---|---|---|---|---|---|---|---|
| BatchTopK-b128 | 16 | 3 | 15.94 ± 0.00 | 15.95 ± 0.02 | 0.8073 ± 0.0003 | 0.3933 ± 0.0111 | 0.4093 ± 0.0111 | 0.1% | 0.2% |
| BatchTopK-b128 | 64 | 3 | 63.69 ± 0.13 | 63.88 ± 0.05 | 0.8732 ± 0.0012 | 0.2000 ± 0.0022 | 0.2129 ± 0.0026 | 0.0% | 2.0% |
| BatchTopK-b32 | 16 | 3 | 15.90 ± 0.02 | 15.93 ± 0.01 | 0.8296 ± 0.0006 | 0.3124 ± 0.0089 | 0.3321 ± 0.0096 | 0.0% | 0.3% |
| BatchTopK-b32 | 64 | 3 | 63.59 ± 0.06 | 63.88 ± 0.01 | 0.8934 ± 0.0001 | 0.1525 ± 0.0025 | 0.1675 ± 0.0023 | 0.0% | 2.4% |
| BatchTopK-b8 | 16 | 3 | 15.90 ± 0.00 | 15.95 ± 0.00 | 0.8436 ± 0.0006 | 0.2735 ± 0.0042 | 0.2948 ± 0.0038 | 0.0% | 0.3% |
| BatchTopK-b8 | 64 | 3 | 63.71 ± 0.15 | 63.91 ± 0.03 | 0.9069 ± 0.0002 | 0.1249 ± 0.0003 | 0.1403 ± 0.0007 | 0.0% | 2.9% |
| BatchTopK-short-b32 | 16 | 3 | 15.93 ± 0.05 | 15.94 ± 0.01 | 0.7932 ± 0.0008 | 0.4511 ± 0.0075 | 0.4648 ± 0.0068 | 0.0% | 0.2% |
| BatchTopK-short-b32 | 64 | 3 | 63.92 ± 0.32 | 63.89 ± 0.01 | 0.8616 ± 0.0008 | 0.2266 ± 0.0047 | 0.2385 ± 0.0034 | 0.0% | 1.7% |
| BatchTopK-short-b8 | 16 | 3 | 16.05 ± 0.05 | 15.95 ± 0.02 | 0.7674 ± 0.0005 | 0.5647 ± 0.0311 | 0.5724 ± 0.0310 | 0.0% | 0.3% |
| BatchTopK-short-b8 | 64 | 3 | 64.25 ± 0.13 | 63.86 ± 0.08 | 0.8418 ± 0.0010 | 0.2883 ± 0.0089 | 0.2982 ± 0.0079 | 0.0% | 1.2% |
| gthr-0.03-perstep-b128 | 16 | 3 | 15.95 ± 0.01 | 15.95 ± 0.01 | 0.7696 ± 0.0025 | 0.5693 ± 0.0162 | 0.5781 ± 0.0156 | 0.6% | 0.2% |
| gthr-0.03-perstep-b128 | 64 | 3 | 63.86 ± 0.02 | 63.94 ± 0.00 | 0.8623 ± 0.0004 | 0.2273 ± 0.0018 | 0.2387 ± 0.0015 | 0.1% | 2.4% |
| gthr-0.03-short-b32 | 16 | 3 | 15.84 ± 0.07 | 15.95 ± 0.01 | 0.7781 ± 0.0007 | 0.5252 ± 0.0208 | 0.5355 ± 0.0213 | 0.0% | 0.2% |
| gthr-0.03-short-b32 | 64 | 3 | 63.62 ± 0.31 | 63.87 ± 0.02 | 0.8558 ± 0.0012 | 0.2447 ± 0.0068 | 0.2554 ± 0.0060 | 0.0% | 1.8% |
| gthr-0.03-short-b8 | 16 | 3 | 16.09 ± 0.17 | 15.95 ± 0.01 | 0.7571 ± 0.0015 | 0.6344 ± 0.0399 | 0.6401 ± 0.0403 | 0.0% | 0.2% |
| gthr-0.03-short-b8 | 64 | 3 | 64.36 ± 0.73 | 63.90 ± 0.03 | 0.8385 ± 0.0012 | 0.3039 ± 0.0040 | 0.3129 ± 0.0025 | 0.0% | 1.3% |
| gthr-A-cut-b128 | 16 | 3 | 16.00 ± 0.04 | 15.95 ± 0.01 | 0.8076 ± 0.0002 | 0.3942 ± 0.0045 | 0.4107 ± 0.0039 | 0.0% | 0.2% |
| gthr-A-cut-b128 | 64 | 3 | 63.93 ± 0.21 | 63.86 ± 0.06 | 0.8742 ± 0.0008 | 0.1955 ± 0.0026 | 0.2089 ± 0.0024 | 0.0% | 2.0% |
| gthr-v2-b128 | 16 | 3 | 15.99 ± 0.05 | 15.93 ± 0.01 | 0.8071 ± 0.0002 | 0.3929 ± 0.0119 | 0.4089 ± 0.0124 | 0.1% | 0.2% |
| gthr-v2-b128 | 64 | 3 | 63.96 ± 0.23 | 63.86 ± 0.05 | 0.8732 ± 0.0011 | 0.1996 ± 0.0022 | 0.2125 ± 0.0025 | 0.0% | 1.9% |
| gthr-v2-b32 | 16 | 3 | 16.02 ± 0.17 | 15.93 ± 0.02 | 0.8297 ± 0.0007 | 0.3141 ± 0.0095 | 0.3339 ± 0.0103 | 0.0% | 0.3% |
| gthr-v2-b32 | 64 | 3 | 64.03 ± 0.67 | 63.88 ± 0.02 | 0.8935 ± 0.0002 | 0.1519 ± 0.0016 | 0.1671 ± 0.0015 | 0.0% | 2.4% |
| gthr-v2-b8 | 16 | 3 | 16.08 ± 0.33 | 15.95 ± 0.02 | 0.8436 ± 0.0007 | 0.2808 ± 0.0105 | 0.3025 ± 0.0105 | 0.0% | 0.3% |
| gthr-v2-b8 | 64 | 3 | 64.18 ± 1.60 | 63.93 ± 0.04 | 0.9069 ± 0.0002 | 0.1234 ± 0.0012 | 0.1388 ± 0.0003 | 0.0% | 2.9% |
| gthr-v2-c0.05-b32 | 16 | 3 | 15.96 ± 0.07 | 15.93 ± 0.01 | 0.8296 ± 0.0006 | 0.3116 ± 0.0070 | 0.3312 ± 0.0073 | 0.0% | 0.3% |
| gthr-v2-c0.05-b32 | 64 | 3 | 63.85 ± 0.34 | 63.90 ± 0.02 | 0.8935 ± 0.0003 | 0.1516 ± 0.0014 | 0.1668 ± 0.0012 | 0.0% | 2.4% |
| gthr-v2-c0.5-b32 | 16 | 3 | 16.00 ± 0.29 | 15.93 ± 0.00 | 0.8297 ± 0.0007 | 0.3150 ± 0.0105 | 0.3343 ± 0.0116 | 0.0% | 0.3% |
| gthr-v2-c0.5-b32 | 64 | 3 | 63.72 ± 1.11 | 63.84 ± 0.01 | 0.8934 ± 0.0002 | 0.1517 ± 0.0017 | 0.1669 ± 0.0013 | 0.0% | 2.4% |
| warm-10+bw-0.03-b128 | 16 | 3 | 15.95 ± 0.05 | 15.93 ± 0.01 | 0.8086 ± 0.0007 | 0.3928 ± 0.0137 | 0.4097 ± 0.0141 | 0.2% | 0.2% |
| warm-10+bw-0.03-b128 | 64 | 3 | 63.86 ± 0.19 | 63.88 ± 0.03 | 0.8737 ± 0.0008 | 0.1974 ± 0.0007 | 0.2106 ± 0.0005 | 0.1% | 1.6% |
| warm-10+bw-0.03-b32 | 16 | 3 | 15.90 ± 0.08 | 15.93 ± 0.01 | 0.8306 ± 0.0008 | 0.3114 ± 0.0081 | 0.3308 ± 0.0087 | 0.2% | 0.2% |
| warm-10+bw-0.03-b32 | 64 | 3 | 63.90 ± 0.36 | 63.89 ± 0.02 | 0.8947 ± 0.0004 | 0.1497 ± 0.0014 | 0.1650 ± 0.0013 | 0.0% | 2.0% |
| warm-10+bw-0.03-b8 | 16 | 3 | 16.00 ± 0.14 | 15.95 ± 0.01 | 0.8443 ± 0.0002 | 0.2728 ± 0.0056 | 0.2948 ± 0.0049 | 0.0% | 0.3% |
| warm-10+bw-0.03-b8 | 64 | 3 | 64.07 ± 0.07 | 63.87 ± 0.07 | 0.9075 ± 0.0002 | 0.1250 ± 0.0009 | 0.1407 ± 0.0015 | 0.0% | 2.7% |

The rule: the new controller against BatchTopK in the six cells

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2-b8 | BatchTopK-b8 | 16 | +0.0001, -0.0001, -0.0001 | -0.0000 | +2.7% | 15.70, 16.20, 16.33 | no | within both margins |
| gthr-v2-b8 | BatchTopK-b8 | 64 | +0.0001, +0.0000, +0.0000 | +0.0000 | -1.2% | 62.33, 64.99, 65.21 | no | within both margins |
| gthr-v2-b32 | BatchTopK-b32 | 16 | +0.0000, -0.0000, +0.0001 | +0.0000 | +0.5% | 15.83, 16.06, 16.15 | no | within both margins |
| gthr-v2-b32 | BatchTopK-b32 | 64 | +0.0000, +0.0000, +0.0002 | +0.0001 | -0.3% | 63.27, 64.29, 64.52 | no | within both margins |
| gthr-v2-b128 | BatchTopK-b128 | 16 | -0.0001, -0.0002, -0.0002 | -0.0001 | -0.1% | 15.94, 16.00, 16.04 | yes | within both margins |
| gthr-v2-b128 | BatchTopK-b128 | 64 | -0.0001, +0.0001, +0.0001 | +0.0000 | -0.2% | 63.75, 63.91, 64.21 | yes | within both margins |

Stage 2: FAILS in 8 contexts at k = 16, 8 contexts at k = 64, 32 contexts at k = 16, 32 contexts at k = 64; fails at 8 or 32 contexts: one retry with an adaptive hand-over; if it still fails there, stop and report

Sensitivity to the gain, 32 contexts (reported, not judged)

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2-c0.05-b32 | BatchTopK-b32 | 16 | -0.0001, +0.0001, -0.0000 | -0.0000 | -0.3% | 15.88, 15.98, 16.02 | yes | within both margins |
| gthr-v2-c0.05-b32 | BatchTopK-b32 | 64 | +0.0000, -0.0000, +0.0002 | +0.0001 | -0.5% | 63.46, 63.97, 64.11 | yes | within both margins |
| gthr-v2-c0.5-b32 | BatchTopK-b32 | 16 | -0.0001, +0.0000, +0.0001 | +0.0000 | +0.8% | 15.68, 16.11, 16.22 | no | within both margins |
| gthr-v2-c0.5-b32 | BatchTopK-b32 | 64 | -0.0000, -0.0000, +0.0001 | +0.0000 | -0.5% | 62.43, 64.35, 64.37 | no | within both margins |
| gthr-v2-b32 | BatchTopK-b32 | 16 | +0.0000, -0.0000, +0.0001 | +0.0000 | +0.5% | 15.83, 16.06, 16.15 | no | within both margins |
| gthr-v2-b32 | BatchTopK-b32 | 64 | +0.0000, +0.0000, +0.0002 | +0.0001 | -0.3% | 63.27, 64.29, 64.52 | no | within both margins |

Why the fixed step lost at 128 contexts: the diagnostics

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-0.03-perstep-b128 | BatchTopK-b128 | 16 | -0.0354, -0.0407, -0.0369 | -0.0377 | +44.8% | 15.94, 15.96, 15.95 | yes | outside the margin on explained variance and on loss increase |
| gthr-0.03-perstep-b128 | BatchTopK-b128 | 64 | -0.0115, -0.0100, -0.0110 | -0.0108 | +13.6% | 63.89, 63.85, 63.85 | yes | outside the margin on explained variance and on loss increase |
| gthr-A-cut-b128 | BatchTopK-b128 | 16 | +0.0005, +0.0001, +0.0002 | +0.0003 | +0.2% | 15.95, 16.01, 16.03 | yes | within both margins |
| gthr-A-cut-b128 | BatchTopK-b128 | 64 | +0.0005, +0.0013, +0.0012 | +0.0010 | -2.2% | 63.73, 63.91, 64.15 | yes | within both margins |
| gthr-0.03-short-b8 | BatchTopK-short-b8 | 16 | -0.0081, -0.0110, -0.0117 | -0.0103 | +12.4% | 15.92, 16.27, 16.09 | no | outside the margin on explained variance and on loss increase |
| gthr-0.03-short-b8 | BatchTopK-short-b8 | 64 | -0.0029, -0.0034, -0.0035 | -0.0033 | +5.4% | 63.55, 64.96, 64.56 | no | outside the margin on loss increase |
| gthr-0.03-short-b32 | BatchTopK-short-b32 | 16 | -0.0136, -0.0157, -0.0159 | -0.0151 | +16.4% | 15.84, 15.77, 15.91 | no | outside the margin on explained variance and on loss increase |
| gthr-0.03-short-b32 | BatchTopK-short-b32 | 64 | -0.0053, -0.0062, -0.0056 | -0.0057 | +8.0% | 63.66, 63.29, 63.90 | no | outside the margin on explained variance and on loss increase |

The warm start with per-latent thresholds at each batch size

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| warm-10+bw-0.03-b8 | BatchTopK-b8 | 16 | +0.0001, +0.0008, +0.0011 | +0.0006 | -0.2% | 15.86, 16.01, 16.13 | yes | within both margins |
| warm-10+bw-0.03-b8 | BatchTopK-b8 | 64 | +0.0005, +0.0006, +0.0007 | +0.0006 | +0.1% | 64.00, 64.14, 64.07 | yes | within both margins |
| warm-10+bw-0.03-b32 | BatchTopK-b32 | 16 | +0.0005, +0.0010, +0.0012 | +0.0009 | -0.3% | 15.83, 15.89, 15.99 | no | within both margins |
| warm-10+bw-0.03-b32 | BatchTopK-b32 | 64 | +0.0009, +0.0014, +0.0016 | +0.0013 | -1.8% | 63.57, 64.28, 63.86 | yes | within both margins |
| warm-10+bw-0.03-b128 | BatchTopK-b128 | 16 | +0.0022, +0.0007, +0.0011 | +0.0013 | -0.1% | 15.90, 15.99, 15.97 | yes | within both margins |
| warm-10+bw-0.03-b128 | BatchTopK-b128 | 64 | +0.0003, +0.0009, +0.0004 | +0.0005 | -1.3% | 63.65, 64.02, 63.91 | yes | within both margins |

The count's trace, from the hand-over on where there is one, at the resolution of one 128-context step (band 5%)

| Arm | k | Labels, one per seed |
|---|---|---|
| gthr-0.03-perstep-b128 | 16 | one-sided early excursion; ringing; one-sided early excursion |
| gthr-0.03-perstep-b128 | 64 | one-sided early excursion; one-sided early excursion; one-sided early excursion |
| gthr-0.03-short-b32 | 16 | one-sided early excursion; one-sided early excursion; clean |
| gthr-0.03-short-b32 | 64 | one-sided early excursion; one-sided early excursion; one-sided early excursion |
| gthr-0.03-short-b8 | 16 | clean; clean; clean |
| gthr-0.03-short-b8 | 64 | clean; clean; clean |
| gthr-A-cut-b128 | 16 | ringing; ringing; ringing |
| gthr-A-cut-b128 | 64 | ringing; ringing; one-sided early excursion |
| gthr-v2-b128 | 16 | clean; one-sided early excursion; one-sided early excursion |
| gthr-v2-b128 | 64 | one-sided early excursion; ringing; one-sided early excursion |
| gthr-v2-b32 | 16 | clean; clean; clean |
| gthr-v2-b32 | 64 | clean; one-sided, not early; clean |
| gthr-v2-b8 | 16 | clean; clean; clean |
| gthr-v2-b8 | 64 | clean; clean; clean |
| gthr-v2-c0.05-b32 | 16 | clean; clean; clean |
| gthr-v2-c0.05-b32 | 64 | clean; one-sided, not early; one-sided, not early |
| gthr-v2-c0.5-b32 | 16 | clean; clean; clean |
| gthr-v2-c0.5-b32 | 64 | clean; clean; clean |

### Where the miss comes from

The threshold a run ends with is the value the last step left it at, and the dual step follows each batch's own
count. BatchTopK's cut varies from batch to batch by 4% to 5% at 8 contexts, about 2% at 32 and 1% at 128 (below),
so the threshold wanders: over the last tenth of training its log has a standard deviation of 1.6% to 2.5% at 8
contexts, 1% at 32 and 0.4% at 128. BatchTopK's own inference threshold is a running mean of its cut and does not
wander. Three things in the runs say the miss is this and nothing else:

- it shrinks with the batch (2.6%, 1.1%, 0.4% at the worst seed) and with the gain (at 32 contexts: 2.4% at gain
  0.5, 1.1% at 0.2, 0.9% at 0.05, which passes the clause);
- the sign of each seed's miss is the same at every batch size (seed 42 under, seeds 0 and 1 over): the last
  contexts of a seed's order are the same at every size;
- replacing each run's final threshold by its running mean, with the memory BatchTopK's inference threshold has at
  that batch size, puts every 8- and 32-context run within 0.7% of k and leaves explained variance where it was.
  Nothing was trained again for this; the thresholds are from the runs' logs and the dictionaries from their
  checkpoints (last table of the next block).

### Stage 1: reads (`python scripts/tables.py controller-reads`, `sweep-reads`)

The cut's noise and the gate's elasticity on held-out batches (mean over seeds; batches of the size the run trained with)

| Arm | k | Coefficient of variation of the batch's cut | Elasticity at the cut | Elasticity at the run's own gate |
|---|---|---|---|---|
| BatchTopK-b128 | 16 | 0.8% | 1.07 | 1.08 |
| BatchTopK-b128 | 64 | 1.0% | 1.11 | 1.11 |
| BatchTopK-b32 | 16 | 1.9% | 1.19 | 1.19 |
| BatchTopK-b32 | 64 | 2.4% | 1.02 | 1.02 |
| BatchTopK-b8 | 16 | 4.0% | 1.13 | 1.13 |
| BatchTopK-b8 | 64 | 5.4% | 0.96 | 0.95 |
| BatchTopK-short-b32 | 16 | 1.5% | 1.16 | 1.16 |
| BatchTopK-short-b32 | 64 | 1.7% | 1.18 | 1.17 |
| BatchTopK-short-b8 | 16 | 2.6% | 1.33 | 1.34 |
| BatchTopK-short-b8 | 64 | 2.9% | 1.24 | 1.23 |
| gthr-0.03-perstep-b128 | 16 | 0.7% | 1.28 | 1.28 |
| gthr-0.03-perstep-b128 | 64 | 1.0% | 1.06 | 1.06 |
| gthr-0.03-short-b32 | 16 | 1.3% | 1.42 | 1.41 |
| gthr-0.03-short-b32 | 64 | 1.6% | 1.16 | 1.17 |
| gthr-0.03-short-b8 | 16 | 2.2% | 1.57 | 1.59 |
| gthr-0.03-short-b8 | 64 | 2.7% | 1.24 | 1.23 |
| gthr-A-cut-b128 | 16 | 0.9% | 1.07 | 1.08 |
| gthr-A-cut-b128 | 64 | 1.0% | 1.13 | 1.13 |
| gthr-v2-b128 | 16 | 0.8% | 1.08 | 1.08 |
| gthr-v2-b128 | 64 | 1.0% | 1.12 | 1.12 |
| gthr-v2-b32 | 16 | 1.9% | 1.19 | 1.19 |
| gthr-v2-b32 | 64 | 2.4% | 1.02 | 1.02 |
| gthr-v2-b8 | 16 | 3.9% | 1.14 | 1.14 |
| gthr-v2-b8 | 64 | 5.7% | 0.96 | 0.95 |
| gthr-v2-c0.05-b32 | 16 | 1.9% | 1.19 | 1.19 |
| gthr-v2-c0.05-b32 | 64 | 2.4% | 1.03 | 1.03 |
| gthr-v2-c0.5-b32 | 16 | 1.9% | 1.19 | 1.19 |
| gthr-v2-c0.5-b32 | 64 | 2.4% | 1.02 | 1.02 |
| warm-10+bw-0.03-b128 | 16 | 0.8% | 1.19 | 1.18 |
| warm-10+bw-0.03-b128 | 64 | 0.9% | 1.22 | 1.23 |
| warm-10+bw-0.03-b32 | 16 | 1.7% | 1.29 | 1.27 |
| warm-10+bw-0.03-b32 | 64 | 2.0% | 1.16 | 1.18 |
| warm-10+bw-0.03-b8 | 16 | 3.6% | 1.23 | 1.23 |
| warm-10+bw-0.03-b8 | 64 | 4.2% | 1.10 | 1.12 |

BatchTopK's cut on held-out batches of each size, from the 32-context dictionaries

| k | 8 contexts | 32 | 128 |
|---|---|---|---|
| 16 | 3.5% | 1.9% | 1.1% |
| 64 | 4.5% | 2.4% | 1.2% |

Price per latent, about 1.0M tokens that no run trained on (32-context dictionaries)

| Arm | k | Live latents | 10th percentile | Median | 90th | 90th over 10th, by seed | Rank correlation with firing rate | with mean activation |
|---|---|---|---|---|---|---|---|---|
| BatchTopK-b32 | 16 | 4092 | 0.043 | 0.062 | 0.098 | 2.4, 2.3, 2.3 | +0.07 | +0.13 |
| BatchTopK-b32 | 64 | 4095 | 0.037 | 0.050 | 0.075 | 2.1, 2.0, 2.0 | +0.09 | +0.01 |
| warm-10+bw-0.03-b32 | 16 | 4078 | 0.043 | 0.062 | 0.100 | 2.4, 2.3, 2.3 | +0.03 | +0.15 |
| warm-10+bw-0.03-b32 | 64 | 4093 | 0.039 | 0.050 | 0.072 | 1.8, 1.8, 1.9 | +0.06 | +0.08 |

Ratios from 1.8 to 2.4; the plan's prediction for stage 3b from the largest: fail, from the smallest: fail.

The new controller's L0 on the test rows: with the threshold as the last step left it, and with its running mean (memory of BatchTopK's own inference threshold); nothing trained again

| Arm | k | Last value, by seed | Furthest from k | Running mean, by seed | Furthest from k | Explained variance, last value | running mean |
|---|---|---|---|---|---|---|---|
| gthr-v2-b32 | 16 | 15.83, 16.06, 16.15 | 1.1% | 15.93, 15.90, 15.89 | 0.7% | 0.8299 | 0.8296 |
| gthr-v2-b32 | 64 | 63.27, 64.29, 64.52 | 1.1% | 63.65, 63.61, 63.59 | 0.6% | 0.8936 | 0.8932 |
| gthr-v2-b8 | 16 | 15.70, 16.20, 16.33 | 2.0% | 15.90, 15.90, 15.92 | 0.6% | 0.8440 | 0.8435 |
| gthr-v2-b8 | 64 | 62.33, 64.99, 65.21 | 2.6% | 63.67, 63.91, 63.86 | 0.5% | 0.9071 | 0.9069 |
| gthr-v2-c0.05-b32 | 16 | 15.88, 15.98, 16.02 | 0.8% | 15.94, 15.91, 15.89 | 0.7% | 0.8297 | 0.8296 |
| gthr-v2-c0.05-b32 | 64 | 63.46, 63.97, 64.11 | 0.9% | 63.63, 63.61, 63.64 | 0.6% | 0.8934 | 0.8933 |
| gthr-v2-c0.5-b32 | 16 | 15.68, 16.11, 16.22 | 2.0% | 15.93, 15.88, 15.88 | 0.7% | 0.8299 | 0.8296 |
| gthr-v2-c0.5-b32 | 64 | 62.43, 64.35, 64.37 | 2.4% | 63.65, 63.62, 63.56 | 0.7% | 0.8933 | 0.8932 |

From the batch-size sweep's own runs (2026-11-14):

Realised L0 on the test rows, as trained

| Contexts a step | k | Arm | Seeds 42, 0, 1 | Mean | Furthest from k |
|---|---|---|---|---|---|
| 8 | 16 | BatchTopK-b8 | 15.90, 15.91, 15.90 | 15.90 | 0.6% |
| 8 | 16 | gthr-0.03-b8 | 15.85, 15.95, 16.03 | 15.94 | 0.9% |
| 8 | 64 | BatchTopK-b8 | 63.55, 63.83, 63.77 | 63.71 | 0.7% |
| 8 | 64 | gthr-0.03-b8 | 63.28, 63.83, 63.96 | 63.69 | 1.1% |
| 32 | 16 | BatchTopK | 15.92, 15.90, 15.88 | 15.90 | 0.7% |
| 32 | 16 | gthr-0.03 | 15.87, 15.96, 16.00 | 15.94 | 0.8% |
| 32 | 64 | BatchTopK | 63.63, 63.62, 63.52 | 63.59 | 0.7% |
| 32 | 64 | gthr-0.03 | 63.45, 63.73, 63.99 | 63.72 | 0.9% |
| 128 | 16 | BatchTopK-b128 | 15.94, 15.95, 15.94 | 15.94 | 0.4% |
| 128 | 16 | gthr-0.03-b128 | 15.95, 15.99, 16.02 | 15.99 | 0.3% |
| 128 | 64 | BatchTopK-b128 | 63.65, 63.58, 63.84 | 63.69 | 0.7% |
| 128 | 64 | gthr-0.03-b128 | 63.78, 63.86, 63.98 | 63.87 | 0.3% |

Explained variance at 8 contexts a step, seed by seed

| k | Arm | Seeds 42, 0, 1 | Global threshold minus BatchTopK |
|---|---|---|---|
| 16 | BatchTopK-b8 | 0.8441, 0.8432, 0.8432 |  |
| 16 | gthr-0.03-b8 | 0.8442, 0.8440, 0.8447 | +0.0000, +0.0008, +0.0015 |
| 64 | BatchTopK-b8 | 0.9066, 0.9071, 0.9066 |  |
| 64 | gthr-0.03-b8 | 0.9071, 0.9075, 0.9074 | +0.0005, +0.0004, +0.0008 |

The count's trace in the 128-context runs of the global threshold (band 5%; logged every 5 steps of 2,312)

| Run | Label | Arrives at step | Largest excess after arriving | Largest shortfall after arriving | Last step outside the band | Mean of |L0/k - 1| over the last tenth |
|---|---|---|---|---|---|---|
| scG-gthr-0.03-b128-k16-s42 | one-sided early excursion | 50 | +3.7% | -5.1% | 155 | 1.0% |
| scG-gthr-0.03-b128-k16-s0 | clean | 50 | +2.7% | -4.7% | none | 1.0% |
| scG-gthr-0.03-b128-k16-s1 | clean | 40 | +2.9% | -3.9% | none | 0.9% |
| scG-gthr-0.03-b128-k64-s42 | clean | 85 | +3.7% | -4.4% | none | 1.1% |
| scG-gthr-0.03-b128-k64-s0 | clean | 90 | +3.3% | -3.8% | none | 0.9% |
| scG-gthr-0.03-b128-k64-s1 | one-sided early excursion | 40 | +2.7% | -10.8% | 80 | 0.9% |

### What the numbers say

- With the hand-over, one global threshold under a dual step reproduces BatchTopK: the largest difference in mean
  explained variance over six cells is 0.0001. The screen's fixed-step arm was 0.0025 ahead of BatchTopK at k = 64
  and 32 contexts; `gthr-v2` is not. That lead belonged to the old arm's start, not to the gate.
- Why the fixed step lost at 128 contexts: its start. It begins at a threshold of 0.001, far under the cut, and
  climbs by at most its step a step while the dictionary trains with hundreds to thousands of latents active. With
  the step count held at 2,312 it loses at every batch size (0.010 of explained variance at 8 contexts, 0.015 at 32,
  0.018 at 128, k = 16); with a quarter of the step it loses twice as much (0.038); started at the first batch's
  cut it loses nothing. So of the plan's three candidates it is the step count, through the share of training the
  climb takes; the step's size matters in the opposite direction to ringing, and batch size matters least.
- The count's trace was not ringing in the sweep's 128-context runs (four clean, two with a small early excursion).
- The hand-over is not needed for quality at 128 contexts: the normalised step started at the first batch's cut is
  within the margins too, 0.0010 ahead at k = 64 in the mean (0.0005 to 0.0013 by seed), with five of six traces
  labelled ringing in the steps after its start.
- The elasticity of the count to the threshold is close to 1 in every trained dictionary here (0.95 to 1.6), so
  the normalised step is nearly the plain multiplicative step with gain 0.2. Its clamp of [0.5, 50] never binds
  after the first steps.
- `warm-10+bw-0.03` is within the margins at all three batch sizes and ahead of BatchTopK in explained variance in
  every seed of every cell, by 0.0005 to 0.0013 in the mean: the screen's finding, at two more batch sizes.
- The price per latent is spread by a factor of 1.8 to 2.4 between its 10th and 90th percentiles, in both kinds of
  dictionary, and is unrelated to firing rate or activation size (rank correlations of 0.15 at most). The plan's
  recorded prediction for stage 3b follows: under 3, a fail.

## 4. What this means for the plan

- The claim stage 2 was to license is supported in substance and not by the letter of its rule: a threshold held by
  dual ascent matches BatchTopK at every batch size, with the same gate in training and at inference. What it does
  not do as specified is end on target in a single run at small batches: the gate it trains with scatters by 1% to
  2.5% around the budget. A running mean of the threshold at inference removes that, at the price that training and
  inference then differ by that scatter; a smaller gain late in training would be another way and was not tried at
  8 contexts.
- Nothing here suggests a lead over BatchTopK for the global threshold. On this testbed it is a tie to four
  decimals.
- Stage 3b goes in with a recorded prediction of failure.

## 5. Not run, and caveats

- The plan's retry (adaptive hand-over) was not run, for the reason in section 1. No other retry was run either:
  the plan allows one, and which one is the lead author's call.
- Stages 3, 4 and 5 were not started. Their code, configs and reading rules exist and are committed (3a, 3b, 4a,
  4b, 5a); 4c and 5b are not built.
- The running-mean check covers the 8- and 32-context runs. The 128-context checkpoints were on the machine
  destroyed first; those runs already meet the clause.
- Count-matching solves the gate's scale on validation rows; on the test rows the matched L0 is then 0.2% to 0.5%
  under k for every arm alike.
- Stage 1 was to be reads without training. No rented run of the screen or the sweep had kept a checkpoint, so
  the reads that need a dictionary were made on stage 2's runs, which is why 24 runs were added. The elasticity at
  T1's scale was not read (no BatchTopK checkpoint there).
- The price read used 8,000 contexts built for the fine-tunes (1.0M tokens no run has trained on); the base runs'
  own held-out rows hold 0.76M.
- Trace labels use a 5% band at the resolution of one 128-context step. That resolution was added after eleven
  logged rows of one run had been seen and before any trace was labelled.
- One small model, one site, a 4,096-latent dictionary.
- Every reading of the plan's wording made without the lead author is listed in `STATUS.md`.

## 6. Next

The lead author's decision on stage 2, then stages 3 to 5 as the plan orders them. The choices as I see them:

1. Keep the clause as read and spend the one retry on the cause: `gthr-v2` with the threshold's running mean as its
   inference gate (18 runs, about $0.60), or with the gain lowered after the hand-over.
2. Rule that "realised L0 within 1% of k" was meant of the mean over seeds, or of a deployed threshold; stage 2 then
   passes on the runs in hand.
3. Run the plan's retry as written, expecting the same result.

## Cost

Two RTX 4090s for 1.30 and 2.41 hours: $1.70 at listed prices, $1.71 by the account's balance ($280.81 to
$279.10), against the plan's cap of $15 for the Pythia stages. Both machines were destroyed and the account lists
no instance (09:53 UTC).

## Addendum, 2026-11-15: the rule at the threshold that ships

The lead author, on the report above: "Re-score quality at the averaged threshold if EV and loss were measured at a
re-solved scalar instead. The rule should be passed with the threshold you will ship. Check the sign of the misses in
the 8 runs. Mixed signs mean noise, which averaging handles. One sign means lag behind a drifting cut, and the
averaging window will matter at other step counts. Fix one averaging rule now (for example, the mean of log theta over
the last 5% of steps) and use it in every later stage. Report as-trained and averaged L0 side by side."

- The sign. Of the eight runs more than 1% off, four are over and four under. The sign follows the seed (42 under, 0
  and 1 over, at every batch size, down to the 128-context runs' 0.4%): a seed's last contexts are the same at every
  batch size. The slope of the log threshold over the last tenth of training is at most 1e-5 a step, which is a lag
  of at most 0.006% in L0 at gain 0.2. It is noise, not lag. A mean over the last 5% of steps trails the end value
  by half its window times that slope: 0.2% of the threshold at most here.
- The rule fixed. The threshold that ships is the geometric mean of the threshold over the last 5% of training
  steps; training goes on with the last value. The same rule is in the hybrid gate (its common scale) and in the
  cross-layer threshold, and in the configs of every later stage (commit e85f0e6).
- What was scored. The 8- and 32-context runs, and the two other gains, were scored again at that threshold from
  their checkpoints and per-step logs (`scripts/rescore_averaged.py`; a test shows this equals a run that keeps the
  mean itself). The six 128-context runs were trained again keeping the mean (`configs/controller-averaged/`),
  because their checkpoints had not been kept; their last-value L0 is the first runs' to the last digit. One rented
  RTX 4090, 0.48 hours, $0.21 at its listed price.
- The comparison is with BatchTopK as it ships, at its own running threshold, not count-matched.

The rule at the threshold that ships (the mean of its log over the last 5% of steps), against BatchTopK as it ships

| Contexts a step | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of BatchTopK's | L0 at the last value, by seed | L0 as shipped, by seed | BatchTopK's L0 as shipped | Shipped L0 within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 16 | +0.0002, -0.0001, -0.0001 | +0.0000 | +2.6% | 15.70, 16.20, 16.33 | 15.93, 15.91, 15.91 | 15.90, 15.91, 15.90 | yes | within both margins |
| 8 | 64 | +0.0001, +0.0001, +0.0001 | +0.0001 | -1.4% | 62.33, 64.99, 65.21 | 63.75, 63.93, 63.87 | 63.55, 63.83, 63.77 | yes | within both margins |
| 32 | 16 | +0.0001, -0.0000, +0.0001 | +0.0001 | +0.5% | 15.83, 16.06, 16.15 | 15.95, 15.90, 15.88 | 15.92, 15.90, 15.88 | yes | within both margins |
| 32 | 64 | +0.0001, +0.0000, +0.0002 | +0.0001 | -0.4% | 63.27, 64.29, 64.52 | 63.70, 63.60, 63.59 | 63.63, 63.62, 63.52 | yes | within both margins |
| 128 | 16 | +0.0001, -0.0002, -0.0002 | -0.0001 | -0.2% | 15.94, 16.00, 16.04 | 15.96, 15.96, 15.93 | 15.94, 15.95, 15.94 | yes | within both margins |
| 128 | 64 | +0.0001, +0.0003, +0.0001 | +0.0002 | -0.4% | 63.75, 63.91, 64.21 | 63.86, 63.77, 63.80 | 63.65, 63.58, 63.84 | yes | within both margins |

Stage 2 at the shipped threshold: PASSES. Frozen: gain 0.2, hand-over after 10% of steps, the threshold averaged over the last 5%.

The other gains at the shipped threshold, 32 contexts

| Gain | k | Mean EV difference | Loss increase difference | L0 at the last value, by seed | L0 as shipped, by seed |
|---|---|---|---|---|---|
| 0.05 | 16 | +0.0001 | -0.4% | 15.88, 15.98, 16.02 | 15.96, 15.91, 15.90 |
| 0.05 | 64 | +0.0001 | -0.6% | 63.46, 63.97, 64.11 | 63.68, 63.64, 63.66 |
| 0.5 | 16 | +0.0000 | +0.9% | 15.68, 16.11, 16.22 | 15.95, 15.87, 15.88 |
| 0.5 | 64 | +0.0001 | -0.6% | 62.43, 64.35, 64.37 | 63.72, 63.59, 63.53 |

At every batch size and both budgets the shipped threshold is within 0.8% of k in every seed, within 0.3 of
BatchTopK's own shipped count, and level with BatchTopK in explained variance to 0.0002. The gain no longer shows in
the count: at 0.05 and at 0.5 the shipped L0 is within 0.8% of k as well (`python scripts/tables.py controller`).

What it costs the claim: the gate used at inference is not the gate of the last training step but its mean; the two
differ by the threshold's scatter, 0.3% at 128 contexts, about 1% at 32 and 1.6% to 2.5% at 8.

Frozen for the later stages: gain 0.2, hand-over after 10% of the steps, both memories 0.99 a step, the threshold
averaged over the last 5% of steps. Stages 3, 4a, 4b and 5a start.

Spend on the plan so far: $1.91 by the account's balance ($280.81 to $278.90). No instance on the account (18:09 UTC).

