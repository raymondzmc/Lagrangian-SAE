# Five checks before stage B and stage C (lead author, 25 Nov)

The lead author's reply to the pause report (`reports/2026-11-25-pause.md`): hold the benchmark evaluation (stage B)
and the full circuit comparison (stage C); run the five items below first, $7 in total, rules committed before each,
spend reported against the cap after each item. This file is those rules. Each item's section is committed before
that item's first run; a change to a rule is its own commit, made before the results it governs are seen.

Spend is counted from the ledger for machines labelled `fu-*`, each machine's cost split between items by the time
its log shows for each. Estimates are at $0.50 an hour with set-up included.

| Item | What | GPU | Estimate |
|---|---|---|---|
| 1 | Qwen2.5-0.5B 30%: mask alone against top-k with the correction, rate tuned | 3 training runs | $1.00 |
| 2 | Role transfer at 30%, 100 contexts | 7 reads of about 35 minutes | $2.40 |
| 3 | Correction read: R as the identity, R as one scalar a layer | reads only | $0.20 |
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
- If a read takes more than 45 minutes at full size, the remaining reads use the first 500 of the 1,000 neurons, and
  every run is reported on those 500 as well, so the comparison stays on one set.

## Item 3. The correction read, no training

For a trained correction, a layer's output is `y R + x S + b` (y: the masked MLP's output; x: the MLP's input; S only
in the arm with a bypass). The read replaces R in every layer at once and scores KL at K on 200 validation contexts:

- **as trained;**
- **identity:** R = I, with b (and S, where the arm has it) kept;
- **scalar:** R = s I with one s a layer, b (and S) kept. s is the least-squares scalar on data: the sum over tokens
  of ⟨y, yR⟩ over the sum of ⟨y, y⟩, measured in the as-trained model on 64 validation contexts that are not scored.
  The trace of R over its width is reported beside it, with no rule;
- **nothing:** R = I, b = 0, S = 0 (the mask alone, on the same rows).

**Runs** (existing checkpoints): the re-mixing-only arm at 5% on both models, three seeds (R and b only: the arm the
question is about); top-k with the correction at 5% on both models and at Qwen2.5-0.5B 30% (tuned), three seeds.

**Rule**, on the re-mixing-only arm, with *recovered* = (KL of nothing − KL of the variant) / (KL of nothing − KL as
trained): the re-mixing is **a rescaling and a shift** if the scalar variant recovers at least 0.8 in every seed on
both models; it is **a change of directions** if the scalar variant recovers under 0.5 in every seed on both models;
otherwise mixed, with the table. The identity variant says how much of the gain is the bias alone. The arms with a
bypass are reported the same way, with no rule (S was trained with R, so a variant there is not a clean read).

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
