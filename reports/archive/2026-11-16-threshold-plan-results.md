# Results of the plan of 2026-11-14: threshold controller, free gate under KL, cross-layer gate

Date: 2026-11-16. Every stage of `plans/archive/2026-11-14-threshold-controller-and-free-gate.md` that its own conditions
allowed has been run. Tables are generated from `runs/` by `scripts/tables.py`; the command is named with each.
Two earlier reports hold the full tables of the Pythia stages: `reports/archive/2026-11-15-controller-stages-1-2.md` and
`reports/archive/2026-11-15-pythia-stage-3.md`.

Names used throughout:

- **BatchTopK**: the reference. At inference it uses a running mean of its batch cut.
- **Global threshold** (`gthr-v2`): one threshold for every latent, moved by a normalised dual step on the L0
  violation, after a start of 10% of the steps that selects like BatchTopK. It ships the mean of its threshold over
  the last 5% of steps.
- **Warm start** (`warm-10+bw-0.03`): the paper's JumpReLU dictionary with per-latent thresholds under the Lagrange
  multiplier, without calibration, kernel width 0.03, BatchTopK's selection for the first 10% of steps.
- **Count-matched**: each dictionary scored with the common scale of its gate re-solved on validation rows so that
  L0 = k. **As shipped**: scored with the gate the run would deploy.
- Margins, from the plan: 0.005 of explained variance and 5% of loss increase. A lead counts only if it holds in
  every seed.

## Summary: what each leg supports

| Leg | The plan's rule | Verdict | In numbers |
|---|---|---|---|
| Dictionaries, global threshold | within both margins of BatchTopK, L0 within 1% of k (stage 2); "report a tie if both candidates are within both margins" (4a) | **Tie with BatchTopK**, at every batch size, budget and scale tried | explained variance within 0.0002 of BatchTopK's in all 13 cells; L0 as shipped within 0.9% of k in every run |
| Dictionaries, warm start with per-latent thresholds | the same | **Tie by the rule**; ahead of BatchTopK in every seed of every cell, past a margin once | +0.0005 to +0.0048 of explained variance; at k = 256 on GPT-2 small, 7.8% less loss increase in both seeds |
| Free gate under a KL fine-tune (3b) | KC's loss increase more than 5% under KA's and KB's in every seed at both budgets | **Fails**, as stage 1's price read predicted | KC is 0.6% to 8.8% under the controls; 4c and 5b are not run |
| Transcoders, budget | within 1% of target L0 | **Hit** | 120.3 to 120.4 and 240.7 to 240.9 against 120 and 240 |
| Transcoders, "one gate for training and inference" (5a) | ... while every deployable BatchTopK gate misses L0 by more than 1% or loses more than a margin | **Not claimed** | the paper's per-latent thresholds miss by 9.2% and 5.2%, as published; but one threshold calibrated after training, and quantile-matched thresholds, land within 0.3% of target and stay within both margins |
| Unifying claim | only if 3b and 4c both passed | **Not supported** | 3b failed |

What holds up, in order of how much I would lean on it:

1. A single threshold held by dual ascent is BatchTopK. On Pythia-70M at three batch sizes and three budgets, on
   GPT-2 small at four budgets, and on a twelve-layer cross-layer transcoder at two, it reproduces BatchTopK's
   reconstruction to within 0.0002 of explained variance (or FVU) and its spliced loss to within the margin, hits its budget, and uses one gate in training and at
   inference up to an average over the last steps. It is the Lagrangian formulation in its barest form, and it is
   a tie.
2. The loss the screen saw at 128 contexts was the old arm's start (a threshold climbing from near zero), not the
   controller and not the batch size. A BatchTopK start removes it.
3. Per-latent thresholds are worth a little, consistently: about 0.001 of explained variance, 0.003 at k = 16 and
   0.005 at k = 256 on GPT-2 small. Only the last passes a margin, on two seeds.
4. Cross-layer BatchTopK's loss at inference, as published, comes from how its per-latent thresholds are estimated,
   not from BatchTopK: a single threshold calibrated on held-out batches recovers its training-time score. So the
   threshold arm's advantage there is that it needs no such step, not that BatchTopK cannot be deployed.
5. Freeing per-latent thresholds under a KL fine-tune does not pay by the margin set for it. The fine-tune itself
   works: it cuts BatchTopK's loss increase by a third.

## 1. Outcome by stage

| Stage | Rule | Outcome |
|---|---|---|
| 1 Reads | none | Cut noise 3.5% to 4.5% of the cut at 8 contexts, about 2% at 32, about 1% at 128; elasticity near 1; price per latent spread by 1.8 to 2.4 (prediction for 3b: fail); the sweep's 128-context traces were not ringing |
| 2 Controller | `gthr-v2` within both margins in six cells with L0 within 1% of k | As first read (L0 at the last value, every seed): fails on the L0 clause at 8 and 32 contexts. At the threshold that ships, which the lead author set as the reading on 2026-11-15: **passes** in all six cells |
| 3a High L0 | exploratory; a difference only if in every seed | `gthr-v2` level with BatchTopK at k = 128; warm start +0.0012 to +0.0015 by seed |
| 3b Free gate under KL | KC more than 5% under KA and KB, every seed, both budgets | **Fails**; implementation check passes; no dense-latent flag |
| 4a T1 scale, k = 16, 64 | tie if both within both margins at both budgets | **Tie** for both candidates |
| 4b T1 scale, k = 128, 256 | (as 4a) | `gthr-v2` level; warm start leads on loss increase at k = 256 in both seeds; the tanh-penalty baseline is far behind and weak as implemented |
| 4c | only if 3b passed | not run |
| 5a Cross-layer | claim only if every deployable BatchTopK gate fails | Threshold arm on target and level; **claim not made**: two calibrated BatchTopK gates hold |
| 5b | only if 3b passed | not run |

## 2. What was run

| Stage | Setup | Runs | Configs | Commit |
|---|---|---|---|---|
| 2 (and 1's reads) | Pythia-70M, block 2, 4,096 latents, 37.6M tokens, 8 / 32 / 128 contexts a step, k = 16, 64, 3 seeds | 102, plus 6 reruns at 128 contexts keeping the averaged threshold | `configs/controller/`, `controller-averaged/` | d3fee38, e85f0e6 |
| 3a | the same at 32 contexts, k = 128 | 9 | `configs/high-l0/` | 5ba2eb1 |
| 3b | fine-tunes of stage 2's dictionaries on 7.5M fresh tokens, k = 16, 64, 3 seeds; pilots on seed 0 at k = 64 | 12 pilots, 24 | `configs/finetune-pilot/`, `finetune/` | 5ba2eb1, c062e7c, b33828b |
| 4a | GPT-2 small, block 8, 24,576 latents, 307M tokens, T1's optimiser, k = 16, 64, 3 seeds | 18 | `configs/scale/` | 5ba2eb1 |
| 4b | the same at k = 128, 256, 2 seeds; tanh-penalty JumpReLU at 4 coefficients, 2 seeds | 12 + 8 | `configs/scale-high/` | 5ba2eb1 |
| 5a | GPT-2 small, all 12 MLPs, 4,096 latents a layer, 102M tokens, total L0 120 and 240, 3 seeds | 12, plus 6 reruns of cross-layer BatchTopK for its scoring | `configs/crosslayer/` | 5ba2eb1, caac31b, b77256b |

Frozen after stage 2 and used unchanged in every later stage: gain 0.2; hand-over after 10% of the steps; memory
0.99 a step for the elasticity and for the cut; elasticity clamp [0.5, 50]; the threshold that ships is the
geometric mean of the threshold over the last 5% of training steps (the same rule for the hybrid gate's common scale
and for the cross-layer threshold).

## 3. Results

### Stage 1: reads

BatchTopK's cut on held-out batches, coefficient of variation, from the 32-context dictionaries
(`python scripts/tables.py controller-reads`):

| k | 8 contexts | 32 | 128 |
|---|---|---|---|
| 16 | 3.5% | 1.9% | 1.1% |
| 64 | 4.5% | 2.4% | 1.2% |

The elasticity of the count to the threshold is 0.95 to 1.6 in every Pythia dictionary. On GPT-2 small it falls
with the budget: 1.18 at k = 16, 1.03 at 64, 0.83 at 128 and 0.48 at 256, under the clamp's floor (table in
stage 4).

Price per latent, 1.0M tokens no run trained on:

| Arm | k | Live latents | 10th percentile | Median | 90th | 90th over 10th, by seed | Rank correlation with firing rate | with mean activation |
|---|---|---|---|---|---|---|---|---|
| BatchTopK-b32 | 16 | 4092 | 0.043 | 0.062 | 0.098 | 2.4, 2.3, 2.3 | +0.07 | +0.13 |
| BatchTopK-b32 | 64 | 4095 | 0.037 | 0.050 | 0.075 | 2.1, 2.0, 2.0 | +0.09 | +0.01 |
| warm-10+bw-0.03-b32 | 16 | 4078 | 0.043 | 0.062 | 0.100 | 2.4, 2.3, 2.3 | +0.03 | +0.15 |
| warm-10+bw-0.03-b32 | 64 | 4093 | 0.039 | 0.050 | 0.072 | 1.8, 1.8, 1.9 | +0.06 | +0.08 |

### Stage 2: the controller at three batch sizes

At the threshold that ships, against BatchTopK as it ships (`python scripts/tables.py controller`):

| Contexts a step | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of BatchTopK's | L0 at the last value, by seed | L0 as shipped, by seed | BatchTopK's L0 as shipped | Shipped L0 within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 16 | +0.0002, -0.0001, -0.0001 | +0.0000 | +2.6% | 15.70, 16.20, 16.33 | 15.93, 15.91, 15.91 | 15.90, 15.91, 15.90 | yes | within both margins |
| 8 | 64 | +0.0001, +0.0001, +0.0001 | +0.0001 | -1.4% | 62.33, 64.99, 65.21 | 63.75, 63.93, 63.87 | 63.55, 63.83, 63.77 | yes | within both margins |
| 32 | 16 | +0.0001, -0.0000, +0.0001 | +0.0001 | +0.5% | 15.83, 16.06, 16.15 | 15.95, 15.90, 15.88 | 15.92, 15.90, 15.88 | yes | within both margins |
| 32 | 64 | +0.0001, +0.0000, +0.0002 | +0.0001 | -0.4% | 63.27, 64.29, 64.52 | 63.70, 63.60, 63.59 | 63.63, 63.62, 63.52 | yes | within both margins |
| 128 | 16 | +0.0001, -0.0002, -0.0002 | -0.0001 | -0.2% | 15.94, 16.00, 16.04 | 15.96, 15.96, 15.93 | 15.94, 15.95, 15.94 | yes | within both margins |
| 128 | 64 | +0.0001, +0.0003, +0.0001 | +0.0002 | -0.4% | 63.75, 63.91, 64.21 | 63.86, 63.77, 63.80 | 63.65, 63.58, 63.84 | yes | within both margins |

The last value of the threshold left L0 more than 1% from k in 8 of 12 runs at 8 and 32 contexts: four over, four
under, the sign fixed by the seed. The threshold's late drift implies a lag of at most 0.006% of L0; it is the
batch's noise passed through the dual step. Count-matched instead of as shipped, the six cells read the same (all
within 0.0001 of explained variance).

Why the screen's fixed step lost at 128 contexts (count-matched):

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

Starting at the first batch's cut (`gthr-A-cut`) removes the loss; a smaller step makes it worse; with the step count
held at 2,312 it loses at every batch size.

### Stage 3: Pythia tests

3a, k = 128, count-matched (`python scripts/tables.py high-l0`):

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2-b32 | BatchTopK-b32 | 128 | +0.0001, +0.0001, +0.0001 | +0.0001 | -0.3% | 126.84, 127.84, 127.99 | yes | within both margins |
| warm-10+bw-0.03-b32 | BatchTopK-b32 | 128 | +0.0012, +0.0015, +0.0015 | +0.0014 | -3.7% | 124.80, 128.00, 127.60 | no | within both margins |

3b, count-matched (`python scripts/tables.py finetune`). K0: BatchTopK fine-tuned on the error alone; KA: BatchTopK
on error and KL; KB: hybrid gate from the warm-start dictionary, offsets frozen; KC: offsets free.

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

| k | Seed | KC's loss increase against KA's | against KB's | More than 5% under both |
|---|---|---|---|---|
| 16 | 0 | -1.4% | -0.6% | no |
| 16 | 1 | -0.9% | -1.8% | no |
| 16 | 42 | -1.6% | -0.9% | no |
| 64 | 0 | -3.0% | -0.7% | no |
| 64 | 1 | -3.6% | -5.3% | no |
| 64 | 42 | -8.8% | -4.0% | no |

Before the fine-tune BatchTopK's loss increase was 0.312 at k = 16 and 0.153 at k = 64. All four arms' pilots chose
the largest of the plan's three learning rates (2e-4).

### Stage 4: GPT-2 small at T1's scale

(`python scripts/tables.py scale`)

| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |
|---|---|---|---|---|---|---|---|---|---|
| BatchTopK | 16 | 3 | 15.97 ± 0.01 | 15.94 ± 0.01 | 0.8208 ± 0.0007 | 0.2364 ± 0.0006 | 0.2415 ± 0.0008 | 15.0% | 0.0% |
| BatchTopK | 64 | 3 | 64.13 ± 0.20 | 63.95 ± 0.04 | 0.8968 ± 0.0001 | 0.0790 ± 0.0004 | 0.0846 ± 0.0001 | 0.7% | 0.2% |
| BatchTopK | 128 | 2 | 128.33 ± 0.02 | 127.90 ± 0.18 | 0.9237 ± 0.0001 | 0.0452 ± 0.0003 | 0.0502 ± 0.0002 | 1.7% | 0.7% |
| BatchTopK | 256 | 2 | 256.56 ± 1.18 | 256.07 ± 0.03 | 0.9484 ± 0.0003 | 0.0236 ± 0.0002 | 0.0276 ± 0.0002 | 11.1% | 3.4% |
| gthr-v2 | 16 | 3 | 15.98 ± 0.02 | 15.97 ± 0.01 | 0.8207 ± 0.0008 | 0.2359 ± 0.0010 | 0.2408 ± 0.0012 | 14.9% | 0.0% |
| gthr-v2 | 64 | 3 | 64.17 ± 0.08 | 63.93 ± 0.04 | 0.8967 ± 0.0002 | 0.0791 ± 0.0002 | 0.0847 ± 0.0002 | 0.8% | 0.2% |
| gthr-v2 | 128 | 2 | 128.36 ± 0.16 | 127.93 ± 0.04 | 0.9236 ± 0.0001 | 0.0451 ± 0.0000 | 0.0503 ± 0.0003 | 1.8% | 0.7% |
| gthr-v2 | 256 | 2 | 257.38 ± 0.75 | 256.08 ± 0.15 | 0.9482 ± 0.0003 | 0.0236 ± 0.0003 | 0.0277 ± 0.0002 | 11.9% | 3.4% |
| warm-10+bw-0.03 | 16 | 3 | 16.03 ± 0.08 | 16.00 ± 0.01 | 0.8239 ± 0.0004 | 0.2364 ± 0.0049 | 0.2421 ± 0.0046 | 5.3% | 0.0% |
| warm-10+bw-0.03 | 64 | 3 | 64.55 ± 0.73 | 63.96 ± 0.06 | 0.8975 ± 0.0001 | 0.0784 ± 0.0005 | 0.0842 ± 0.0002 | 0.8% | 0.1% |
| warm-10+bw-0.03 | 128 | 2 | 123.50 ± 3.81 | 127.89 ± 0.08 | 0.9247 ± 0.0001 | 0.0455 ± 0.0005 | 0.0506 ± 0.0002 | 0.8% | 0.5% |
| warm-10+bw-0.03 | 256 | 2 | 252.44 ± 7.26 | 255.95 ± 0.03 | 0.9532 ± 0.0002 | 0.0218 ± 0.0007 | 0.0252 ± 0.0002 | 2.8% | 2.0% |

4a, count-matched against BatchTopK:

| Arm | Against | k | EV difference, seeds 42, 0, 1 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2 | BatchTopK | 16 | -0.0001, +0.0001, -0.0001 | -0.0000 | -0.2% | 16.01, 15.98, 15.96 | yes | within both margins |
| gthr-v2 | BatchTopK | 64 | -0.0002, +0.0000, -0.0001 | -0.0001 | +0.1% | 64.10, 64.16, 64.26 | yes | within both margins |
| warm-10+bw-0.03 | BatchTopK | 16 | +0.0035, +0.0029, +0.0032 | +0.0032 | +0.0% | 15.95, 16.05, 16.11 | yes | within both margins |
| warm-10+bw-0.03 | BatchTopK | 64 | +0.0007, +0.0006, +0.0009 | +0.0007 | -0.8% | 63.70, 64.94, 65.01 | no | within both margins |

4b:

| Arm | Against | k | EV difference, seeds 42, 0 | Mean | Loss increase difference, share of the reference's | L0 as trained, by seed | Within 1% of k | Standing |
|---|---|---|---|---|---|---|---|---|
| gthr-v2 | BatchTopK | 128 | -0.0000, -0.0001 | -0.0001 | -0.3% | 128.25, 128.47 | yes | within both margins |
| gthr-v2 | BatchTopK | 256 | -0.0001, -0.0002 | -0.0002 | -0.1% | 256.85, 257.91 | yes | within both margins |
| warm-10+bw-0.03 | BatchTopK | 128 | +0.0011, +0.0010 | +0.0010 | +0.6% | 120.81, 126.19 | no | within both margins |
| warm-10+bw-0.03 | BatchTopK | 256 | +0.0048, +0.0048 | +0.0048 | -7.8% | 247.30, 257.57 | no | leads on loss increase in every seed |

The global threshold's count:

| k | Seed | L0 at the last value | L0 as shipped | BatchTopK's L0 as shipped, same seed |
|---|---|---|---|---|
| 16 | 42 | 15.93 (-0.4%) | 16.01 (+0.0%) | 15.99 |
| 16 | 0 | 16.34 (+2.1%) | 15.98 (-0.1%) | 15.97 |
| 16 | 1 | 16.14 (+0.9%) | 15.96 (-0.3%) | 15.97 |
| 64 | 42 | 63.44 (-0.9%) | 64.10 (+0.2%) | 64.01 |
| 64 | 0 | 65.98 (+3.1%) | 64.16 (+0.2%) | 64.01 |
| 64 | 1 | 65.13 (+1.8%) | 64.26 (+0.4%) | 64.36 |
| 128 | 42 | 126.16 (-1.4%) | 128.25 (+0.2%) | 128.31 |
| 128 | 0 | 131.71 (+2.9%) | 128.47 (+0.4%) | 128.35 |
| 256 | 42 | 246.98 (-3.5%) | 256.85 (+0.3%) | 255.72 |
| 256 | 0 | 262.19 (+2.4%) | 257.91 (+0.7%) | 257.39 |

The tanh-penalty JumpReLU, read at each budget by interpolation between coefficients:

| k | Seed | Coefficients either side (their L0) | Explained variance | minus BatchTopK's | Loss increase | minus BatchTopK's |
|---|---|---|---|---|---|---|
| 128 | 42 | 0.25 (275), 0.6 (56) | 0.8764 | -0.0473 | 0.1325 | +0.0875 |
| 128 | 0 | 0.25 (263), 0.6 (49) | 0.8818 | -0.0418 | 0.1213 | +0.0759 |
| 256 | 42 | 0.25 (275), 0.6 (56) | 0.9161 | -0.0325 | 0.0630 | +0.0395 |
| 256 | 0 | 0.25 (263), 0.6 (49) | 0.9169 | -0.0312 | 0.0601 | +0.0363 |

Its runs as trained (between 23% and 65% of its latents never fire):

| Coefficient | Seed | L0 | Explained variance | Loss increase | Never fire |
|---|---|---|---|---|---|
| 0.04 | 0 | 715.1 | 0.9982 | 0.0001 | 22.7% |
| 0.04 | 42 | 717.8 | 0.9982 | 0.0001 | 22.7% |
| 0.1 | 0 | 581.7 | 0.9866 | 0.0054 | 34.1% |
| 0.1 | 42 | 581.0 | 0.9866 | 0.0055 | 34.4% |
| 0.25 | 0 | 263.1 | 0.9183 | 0.0577 | 63.2% |
| 0.25 | 42 | 275.2 | 0.9202 | 0.0557 | 65.3% |
| 0.6 | 0 | 49.0 | 0.8331 | 0.2062 | 23.1% |
| 0.6 | 42 | 56.5 | 0.8296 | 0.2147 | 39.2% |

The cut's noise and the elasticity at this scale (batches of 8 contexts, 8,184 tokens):

| Arm | k | Runs | Coefficient of variation of the batch's cut | Elasticity at the cut | Elasticity at the run's own gate |
|---|---|---|---|---|---|
| BatchTopK | 16 | 3 | 2.9% | 1.18 | 1.18 |
| BatchTopK | 64 | 3 | 4.3% | 1.03 | 1.02 |
| BatchTopK | 128 | 2 | 4.9% | 0.83 | 0.83 |
| BatchTopK | 256 | 2 | 7.7% | 0.48 | 0.47 |
| gthr-v2 | 16 | 3 | 2.8% | 1.18 | 1.18 |
| gthr-v2 | 64 | 3 | 4.4% | 1.03 | 1.02 |
| gthr-v2 | 128 | 2 | 5.1% | 0.83 | 0.83 |
| gthr-v2 | 256 | 2 | 9.3% | 0.47 | 0.47 |
| warm-10+bw-0.03 | 16 | 3 | 2.2% | 1.43 | 1.31 |
| warm-10+bw-0.03 | 64 | 3 | 3.7% | 1.12 | 1.13 |
| warm-10+bw-0.03 | 128 | 2 | 4.0% | 1.04 | 1.08 |
| warm-10+bw-0.03 | 256 | 2 | 5.3% | 0.73 | 0.78 |

Sparse probing and the decoder scores do not separate the arms in a way that holds across budgets:

| Arm | k | On 1 latent | On 5 latents | Pairwise cosine |
|---|---|---|---|---|
| gthr-v2 | 16 | +0.001, -0.001, -0.024 | -0.012, -0.000, +0.019 | -0.00004, -0.00002, +0.00002 |
| gthr-v2 | 64 | +0.002, +0.000, +0.001 | +0.004, -0.016, +0.003 | -0.00002, +0.00002, -0.00002 |
| gthr-v2 | 128 | -0.002, +0.004 | -0.010, -0.005 | +0.00002, -0.00003 |
| gthr-v2 | 256 | -0.002, +0.012 | -0.006, -0.000 | -0.00007, -0.00006 |
| warm-10+bw-0.03 | 16 | -0.002, +0.001, +0.002 | +0.021, +0.014, +0.033 | +0.00011, +0.00021, +0.00005 |
| warm-10+bw-0.03 | 64 | -0.018, -0.020, -0.023 | +0.009, -0.004, -0.004 | -0.00034, -0.00038, -0.00041 |
| warm-10+bw-0.03 | 128 | +0.049, +0.026 | +0.013, -0.005 | -0.00059, -0.00071 |
| warm-10+bw-0.03 | 256 | -0.015, -0.080 | +0.016, -0.000 | -0.00024, -0.00032 |

Training time on an RTX 4090, mean of ten runs each: BatchTopK 1.75 h, global threshold 1.29 h, warm start 1.33 h
(different rented machines of the same model, so the ratio is indicative).

### Stage 5: cross-layer transcoder

(`python scripts/tables.py crosslayer`) Total budget 120:

| Gate | L0, by seed | FVU | Loss increase, all MLPs replaced | KL | Never fire | Largest per-layer L0 gap from BatchTopK in training |
|---|---|---|---|---|---|---|
| BatchTopK, its training selection | 120.0, 120.0, 120.0 | 0.3095 ± 0.0001 | 0.4068 ± 0.0011 | 0.4128 ± 0.0011 | 3.8% | 0.0 |
| BatchTopK, the paper's per-latent thresholds | 109.0, 108.9, 108.9 | 0.3192 ± 0.0001 | 0.4380 ± 0.0002 | 0.4433 ± 0.0008 | 5.2% | 1.3 |
| BatchTopK, quantile-matched thresholds | 119.7, 119.7, 119.7 | 0.3096 ± 0.0001 | 0.4079 ± 0.0009 | 0.4140 ± 0.0011 | 5.0% | 0.0 |
| BatchTopK, one calibrated threshold | 119.8, 119.7, 119.7 | 0.3095 ± 0.0001 | 0.4071 ± 0.0011 | 0.4131 ± 0.0011 | 3.8% | 0.0 |
| One threshold, as trained | 120.3, 120.3, 120.4 | 0.3093 ± 0.0001 | 0.4065 ± 0.0011 | 0.4126 ± 0.0009 | 3.8% | 0.2 |

Total budget 240:

| Gate | L0, by seed | FVU | Loss increase, all MLPs replaced | KL | Never fire | Largest per-layer L0 gap from BatchTopK in training |
|---|---|---|---|---|---|---|
| BatchTopK, its training selection | 240.0, 240.0, 240.0 | 0.2712 ± 0.0002 | 0.3245 ± 0.0012 | 0.3303 ± 0.0011 | 2.0% | 0.0 |
| BatchTopK, the paper's per-latent thresholds | 227.4, 227.4, 227.4 | 0.2760 ± 0.0001 | 0.3364 ± 0.0011 | 0.3423 ± 0.0011 | 2.7% | 1.4 |
| BatchTopK, quantile-matched thresholds | 239.6, 239.5, 239.6 | 0.2712 ± 0.0002 | 0.3246 ± 0.0010 | 0.3308 ± 0.0010 | 2.5% | 0.1 |
| BatchTopK, one calibrated threshold | 239.6, 239.6, 239.6 | 0.2712 ± 0.0002 | 0.3245 ± 0.0010 | 0.3306 ± 0.0011 | 2.0% | 0.1 |
| One threshold, as trained | 240.7, 240.7, 240.9 | 0.2709 ± 0.0002 | 0.3236 ± 0.0012 | 0.3297 ± 0.0012 | 1.9% | 0.1 |

Against its own training-time score, cross-layer BatchTopK under the paper's per-latent thresholds loses 9.2% of
its L0, 0.010 of FVU and 7.7% of loss increase at 120 (5.2%, 0.005 and 3.7% at 240): the published miss, in kind.
Under one threshold calibrated on 200 validation contexts it loses 0.2% of L0 and at most 0.1% of loss increase. The threshold arm,
with no calibration, is 0.3% over its budget and level on FVU and loss; its allocation over layers is the same as
BatchTopK's to within 0.2 latents a layer. A run takes 3.9 h against 4.2 h.

## 4. What this means for the paper

- Contribution 1 (a stated L0 in one run) can be stated in a form that no longer loses to BatchTopK anywhere it was
  tested: a single threshold priced by dual ascent, or per-latent thresholds after a BatchTopK start. Both are
  ties by the margins set beforehand. The single threshold adds a quarter less training time at this scale and no
  post-hoc threshold step; the per-latent version adds 0.001 to 0.005 of explained variance.
- Contribution 2 (better reconstruction at equal L0) is not recovered. The one result past a margin is the warm
  start at k = 256 on GPT-2 small (loss increase 7.8% lower, two seeds), where BatchTopK leaves 11% of its latents
  dead and the warm start 3%. That is one cell.
- The free gate does not become a contribution, and with it the unifying claim goes.
- The transcoder leg does not give "BatchTopK cannot be deployed without a miss". It gives a narrower and still
  true statement: the estimator the Cross-Layer TopK paper uses for BatchTopK's inference thresholds is what
  misses, and a threshold trained by dual ascent needs no estimator.
- Nothing here changes the week-1 decision report's branch (the neuron basis); the T3 ablations run under their
  own plan. Venue and framing stay with the lead author.

## 5. Deviations from the plan, what was not run, and caveats

Decided by the lead author during the round:

- 2026-11-15: stage 2's rule is read at the threshold that ships, and that threshold is the mean of its log over the
  last 5% of steps, in every later stage. The first reading (fail on the L0 clause) is kept in the stage 1 to 2
  report.

Decided without the lead author, each before the runs it governs unless marked:

- Stage 1 could not be reads only: no earlier rented run had kept a checkpoint. Stage 2 trained BatchTopK again in
  all six cells and the warm start at 32 contexts (24 runs beyond the plan's list). The elasticity at T1's scale was
  read from stage 4's own runs.
- The plan's retry for a stage 2 failure (an adaptive hand-over) was not run; the miss was not in the hand-over.
- The six 128-context `gthr-v2` runs were trained again to keep the averaged threshold (their first checkpoints
  were gone); the others were scored again from checkpoints and per-step logs.
- "Within both margins" is read on the mean paired difference, "a lead" needs every seed past the margin.
- Fresh contexts for the fine-tunes were built: 70,000 new OpenWebText rows, checked against T1's file. The two
  Pythia files were joined on the laptop (a file copy); every run was on a rented GPU.
- The price read used 8,000 of those new contexts (the base runs' held-out rows total 0.76M tokens, under 1M).
- 3b's learning rate is the pilot rate with the lowest count-matched loss increase on validation rows.
- The decoder-projection score exists in two versions of the cited paper; both are computed.
- Sparse probing is a small implementation on two public sets, not SAEBench.
- The tanh-penalty recipe keeps this pipeline's unit-norm decoder and T1's optimiser, with no dead-latent loss but
  its pre-activation term. Its coefficients were a guess made before any run.
- Stage 5: the paper's per-latent thresholds are averaged over the last tenth of training (the paper does not say
  which batches). The loss "with all layers replaced" replaces every MLP's output by its reconstruction from the
  clean run's inputs; reconstructions are not fed forward.
- Stage 5's margins are applied to FVU where a dictionary has explained variance.

Not run:

- 4c and 5b, by the plan's condition (3b failed). Neither was built.
- The rank-2 adapter rerun: its trigger (KC with more dense latents than KA) did not occur.
- No learning rate above 2e-4 for the fine-tunes, though every pilot chose the edge of the range.
- More tanh coefficients. The four bracket both budgets only loosely (L0 of about 50 and 270 either side), and the
  runs leave 23% to 65% of latents dead, so this baseline says little about the published recipe at its best.

Faults of mine, and what they cost:

- The hybrid-gate pilots failed in seconds: the check that loads a base checkpoint did not know two buffers added
  the same afternoon. Fixed with a test; about ten minutes and $0.30.
- The script that scores cross-layer BatchTopK under its inference gates held 15 GB of calibration activations on
  the GPU and ran out of memory on all six stage 5 machines, and my collection loop destroyed the machines without
  checking for the scores. The six BatchTopK runs were trained again (their training-time scores reproduce the
  first runs' to four decimals) after the fixed script had passed a full-size check: about $12 and five hours.
- One commit went in with a failing test; fixed in the next.

Caveats:

- Seeds: three at k = 16 and 64 and on the cross-layer setup, two at k = 128 and 256 on GPT-2 small.
- 3b's bases differ: KB and KC start from the warm-start dictionary, K0 and KA from BatchTopK's (0.001 of
  explained variance apart before any fine-tune).
- The warm start's L0 as trained is up to 5.6% from k at k = 128 and 256 on GPT-2 small; its comparisons are
  count-matched.
- At k = 256 on GPT-2 small the elasticity is under the controller's clamp floor; the controller still held the
  count, with a larger scatter (last values up to 3.5% off, shipped values within 0.7%).
- Four rented machines were dropped (one slow, one dead GPU, one overloaded host, one slow on its second queue);
  their runs were moved and no finished run was lost.
- One model family (Pythia-70M, GPT-2 small) and one dataset.

## 6. Next

The lead author's call. What I would test first if the single threshold is to carry a claim: whether its training
time advantage survives a like-for-like timing on one machine, and whether the warm start's lead at k = 256 holds on
a third seed and with BatchTopK's dead latents addressed.

## Spend

| Stage | Machines (dropped) | Machine-hours | At listed prices | Cap |
|---|---|---|---|---|
| 1 and 2 | 3 (0) | 4.2 | $1.92 | $15 for the Pythia stages |
| 3 | 3 (1) | 2.5 | $1.10 | (same cap) |
| 4 | 15 (2) | 65.7 | $30.33 | $40 |
| 5 | 13 (1) | 77.7 | $36.27 | $45 |
| Total | 34 (4) | 150.1 | $69.62 | $100 |

By the account's balance the round cost $69.89 ($280.81 to $210.92). No instance is left on the account (checked
2026-11-16 07:56 UTC). Stage 5 includes about $12 for the reruns described above.
