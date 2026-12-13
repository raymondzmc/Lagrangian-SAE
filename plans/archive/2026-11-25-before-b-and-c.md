# Five checks before stage B and stage C (lead author, 25 Nov)

The lead author's reply to the pause report (`reports/archive/2026-11-25-pause.md`): hold the benchmark evaluation (stage B)
and the full circuit comparison (stage C); run the five items below first, $7 in total, rules committed before each,
spend reported against the cap after each item. This file is those rules. Each item's section is committed before
that item's first run; a change to a rule is its own commit, made before the results it governs are seen.

Spend is counted from the ledger for machines labelled `fu-*`, each machine's cost split between items by the time
its log shows for each. Estimates are at $0.50 an hour with set-up included.

| Item | What | GPU | Estimate |
|---|---|---|---|
| 1 | Qwen2.5-0.5B 30%: mask alone against top-k with the correction, rate tuned | 3 training runs | $1.00 |
| 2 | Role transfer at 30%, 100 contexts | 7 reads of about 35 minutes | $2.40 |
| 3 | Replaced on 25 Nov: what the re-mixing is (no-training read; then offset + scalar trained) | reads; 4 to 12 training runs | $1.05 to $2.65, own cap $6 |
| 4 | Circuit pilot: a per-prompt attribution baseline | scoring only | $0.15 |
| 5 | Noise in the two healthy cells; the kernel band at the worst checkpoint | 2 training runs, 2 reads | $0.60 |
| | | **Total** | **$4.35 of $7** |

If the running total with the next item's estimate would pass $7, that item is cut down or not run, and the report
says which.

## Item 1. Qwen2.5-0.5B at 30% (K = 35,016), three seeds: the mask alone against top-k with the correction

- **Mask alone:** `nq-M-dual-lr0.01-K35016-s{42,0,1}`, existing (rate 0.01, 5,000 steps).
- **Top-k with the correction:** uniform top-k with the published correction (`topk-uniform+rcorr`), 5,000 steps, the
  same data order, split and scoring as the mask. Its rate is chosen on seed 42 by validation KL at the end
  (`neurons.chosen_rate`) over the grid of D3, {1e-6, 1e-5, 1e-4, 1e-3}. Pilots at 1e-5, 1e-4 and 1e-3 exist; 1e-6 is
  new. If the chosen rate is the grid's lowest, 1e-7 is piloted as well and the choice is made again; no rate is
  added for any other reason. Seeds 0 and 1 are then trained at the chosen rate.
- **Measure:** test KL at a matched count (`eval_matched.kl`), per seed.
- **Rule** (the rule of 19 Nov): an arm *beats* the other if its KL is lower in every seed and at least 15% lower on
  the mean. Otherwise *neither*. The earlier three-seed runs at 30% (rate 1e-4: 0.187 to 0.199; doubled length at
  1e-5: 0.101) are not part of this comparison: the first is not tuned, the second is twice as long as the mask's run.
- The tuning is not symmetric and the report says so: the mask's rate was chosen from {0.1, 0.01} by the two-rate
  procedure, the correction's from four rates.

## Item 2. Role transfer at 30%, 100 contexts, existing checkpoints

- **Measure:** `usefulness.role_transfer` as in stage A3, with 100 validation contexts in place of 16 and the same
  1,000 neurons (seed 0 of the draw). Direction agreement, per run.
- **Runs:** the mask alone, `nq-M-dual-lr0.01-K35016-s{42,0,1}`; top-k with the tuned correction,
  `nql-topk-uniform+rcorr-tuned-K35016-s{42,0,1}` (rate 1e-5; these are the doubled-length runs, the only three-seed
  checkpoints of the tuned correction that exist; the report says so). For reference, with no rule: uniform top-k
  with nothing trained, seed 42.
- **Rule** (A3's, at this cell): the mask is the more faithful stand-in if its direction agreement is at least 0.05
  above top-k with the correction's in every seed. The correction is the more faithful stand-in under the same
  margin the other way. Otherwise neither is.
- **Changed on 25 Nov before any role read had started** (found by the independent review): the read takes whole
  batches of 8 contexts, so "100 contexts" would have read 96. The reads use 104 (13 batches), and the report says 104.
- If a read takes more than 45 minutes at full size, the remaining reads use the first 500 of the 1,000 neurons, and
  every run is reported on those 500 as well, so the comparison stays on one set.

## Item 3, replaced by the lead author on 25 Nov (before any result of the first version was seen)

The first version of this item (R as the identity, R as one scalar a layer, rule on the share of the gain
recovered) is withdrawn with its rule. Its read was already in the command of a machine that was still receiving
its files when the replacement arrived; it computes three of step 1's rows and is used for them, under the rules
below. Cap for this item: $6, read as this item's own cap beside the $7 of the others (the lead author is asked;
see "Order, and the cap").

### Step 0. What the earlier runs used (from the code and the checkpoints, no GPU)

- **Off value.** `trainable.off_value` defaults to `zero` in the config schema, and every neuron-mask run of the
  plan sets `mean`: a dropped neuron takes its mean activation over the calibration tokens (`mask.baseline`,
  non-zero in the checkpoints). So "top-k alone" in every table is mean replacement.
- **The re-mixing-only arm included the offset.** Its layer output is `y R + b`; b (one vector of the residual width
  a layer) starts at zero and is trained with R. Its norm in the trained Qwen2.5-0.5B checkpoint is 0.05 to 0.07 a layer.
- **The form of R.** One full square matrix of the residual width a layer (896 x 896 on Qwen2.5-0.5B, 768 x 768 on
  GPT-2 small), started at the identity, unconstrained, applied to the masked MLP's output after it is written in
  the residual basis. In the trained checkpoints its diagonal averages 0.98 to 1.00 and R - I has a Frobenius norm
  of 3 to 4 a layer.

### Step 1. No training: the re-mixing-only checkpoints at 5%, both models, three seeds

KL at K on 200 validation contexts, with R replaced in every layer at once and b kept unless stated:

- **as trained** (R, b);
- **offset only:** R = I;
- **offset + scalar:** R = s I, one s a layer, the least-squares scalar (sum of <y, yR> over sum of <y, y> in the
  as-trained model, on 64 validation contexts that are not scored);
- **offset + top 1, 8, 64 directions of R - I:** R = I + the best rank-r approximation of R - I (its r largest
  singular values and their vectors), r = 1, 8, 64;
- **mean replacement with no trained parts:** R = I, b = 0, which is top-k alone as every table has it (step 0).

Reported per run, and as the share of the trained gain kept: (KL of mean replacement - KL of the variant) / (KL of
mean replacement - KL as trained). No rule: step 2 carries the verdict.

### Step 2. Training: offset + one scalar a layer

A new correction form, `scale`: a layer's output is `s y + b`, s one number a layer started at 1, b started at zero.
Trained at 5% on GPT-2 small (K = 1,848, the doubled length its 5% cell uses) and Qwen2.5-0.5B (K = 5,832), seed 42:

- **on top-k** (`topk-uniform+scale`): the mask fixed, s and b trained, everything else as the re-mixing-only arm
  (rate 1e-4, the rate that arm's pilots chose on both cells);
- **on the learned mask** (`M-dual+scale-joint`): thresholds trained jointly with s and b from the first step, the
  count held at K by the multiplier, everything else as the joint arm of 19 Nov (thresholds at 0.1, the add-on at
  1e-4).

No rate is tuned. The trained scalars are reported; Adam at 1e-4 can move a scalar by about 0.3 over a run, and a
scalar that moved by more than 0.15 is flagged as possibly held back by the rate.

**Seeds 0 and 1** (both arms, both models) are trained only if, on seed 42, top-k with the add-on is within 30% of
the re-mixing-only arm on both models (KL no more than 1.30 times re-mixing-only's, same seed).

**Rules** (test KL at a matched count, per seed):
- **"Bias and rescale":** the re-mixing is a bias and a rescale if top-k with offset + scalar is within 15% of the
  re-mixing-only arm (KL no more than 1.15 times) in every seed on both models. If seeds 0 and 1 were not trained,
  the answer is no, from seed 42.
- **The mask leads** under this add-on if the learned mask with offset + scalar is at least 15% below top-k with
  offset + scalar (KL no more than 0.85 times) in every seed on both models. With seed 42 only it is reported as
  preliminary, either way.

### Order, and the cap

Step 1 (about $0.25), then step 2's four seed-42 runs (about $0.80), then the eight further runs if the 30%
condition holds (about $1.60). The first two fit under $7 for all five items together, so they do not depend on how
the $6 is read; the eight further runs are launched only if the lead author's $6 is this item's own cap, or if the
total with them stays under whichever cap the lead author confirms.

## Item 4. The circuit pilot: a per-prompt attribution baseline

On the design check's set-up (GPT-2 small, MIB IOI, 1,000 test prompts, seed 42, the five budgets, attention intact,
a dropped neuron at its counterfactual value), with the saved task-trained masks and no new training. Two baselines
are added, both from attribution on the prompt being scored (|a − a′| |dm/da|, the answer's logit difference, the
total derivative, per token and neuron):

- **per prompt, neurons:** the K neurons with the highest attribution summed over the prompt's positions, kept at
  every position of that prompt (a circuit per prompt);
- **per prompt, pairs:** the K × (positions) (position, neuron) pairs with the highest attribution on that prompt,
  so K neurons a token on average (the same freedom as the task-trained mask).

Both see the scored prompt's own answer and counterfactual; the task-trained mask sees neither at test time. The
report says so.

**Rule:** the statement "per token, the task-trained mask is ahead at small sizes" stands if its faithfulness is
above both baselines' at 2%, 5% and 10%. If either baseline is level or ahead (within 0.02 or above) at any of the
three, the statement is withdrawn for that size. One seed: preliminary either way. Distinct neurons (any prompt, at
least half, every prompt) are reported for the per-prompt neurons baseline.

## Item 5. Noise in the two healthy cells; the kernel band at the worst checkpoint

**5a. Noise.** The instrumented run of Part 1 (each threshold's path and reversals, 21 snapshots) is repeated in the
two healthy cells at their own settings, seed 42: Qwen2.5-0.5B 5% (K = 5,832) and GPT-2 small 30% (K = 11,064), both
at rate 0.1. Read as in Part 1: per window between snapshots, the median reversal rate and the median net movement
over path; the half-batch sign agreement of the gradient (whole loss, and KL alone) at the first snapshot after the
start, at 30% of training and at the end. The failing cell's numbers (Qwen2.5-0.5B 30%, rate 0.1): reversal rate
0.129 to 0.137, net over path 0.16 to 0.23, half-batch agreement 0.50 to 0.51.

**Rule:** a measurement *separates* the failing cell from the healthy ones if both healthy cells are outside the
failing cell's range on the same side, in every window after the first: reversal rate below 0.11, or net over path
above 0.30, or half-batch agreement above 0.55 at all three points. If none separates, the report says that noise,
as measured, is the same in cells that train well, and R1's finding "noise" is not what distinguishes the failing
cell.

**5b. The kernel band.** For a threshold mask, a neuron's threshold gets a gradient only from tokens whose
magnitude is inside the kernel's band (|m − θ| < width / 2). Per neuron, the expected number of scored tokens in the
band per training step (8 contexts) is measured on 64 validation contexts. Reported: the share of thresholds with
**under one token a step** ("almost none": fixed here, before the read), the share with none at all on the 64
contexts, the share under ten a step, and the median. At Qwen2.5-0.5B 30%, seed 42: the starting mask, the rate-0.1
run's worst checkpoint (step 1,500), its end, and the rate-0.01 mask. In the healthy cells: start, 30% of training
and end of the existing rate-0.1 runs with snapshots. No rule: the lead author asked for the number.

## Not in these items

Stage B, stage C's full comparison, step 4, any second grid after a result is seen, pushing.
