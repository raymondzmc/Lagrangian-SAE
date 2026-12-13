# Improvement loop: round log

The brief is `plans/archive/2026-11-27-improvement-loop.md`. One section per round: hypotheses, experiment, result,
decision, cost. Run ids link to `runs/<id>/` (hypothesis, digest, postmortem); `runs/INDEX.md` has one line per run.

## How the budget is read

The brief's two figures are blank (`$[TOTAL]`, `$[PER ROUND]`). The lead author's instruction with the brief was
"use the remaining budget in vast.ai". The account held **$187.04** when the work began (27 Nov), so:

- **Total cap: $187.04**, counted from the account's credit. Work stops at $180 spent, so that no machine is
  running when the account reaches zero.
- **Per round:** no figure was given. Each round's cost is quoted here before its machines are rented. A round
  quoted above $30 waits for the lead author; a smaller one proceeds. The $30 is my reading, not the lead
  author's, and is the first thing to correct if it is wrong.

Spend is the fall in the account's credit, read before and after each round.

## Round 0 (27 Nov): the tools, no training

Built before any run, as the brief requires:

- `src/lsae/training/probe.py`: the probe. A run with `log.probe` measures itself on the last 8 validation
  contexts (rows 40,992 to 41,000; never test rows) every 10 steps to step 500 and every 50 after, and at about 14
  log-spaced steps takes the reads that cost a pass a layer. Written to `runs/<id>/metrics.parquet`.
- `scripts/digest.py`, `scripts/logq.py`, `runs/SCHEMA.md`, `runs/INDEX.md`.
- At the end of a run, `validation_at_k`: KL at exactly K on validation rows 40,400 to 40,992 (592 contexts),
  with the scale solved on rows 40,000 to 40,400 as the matched test scoring solves it. **This is the number every
  choice of the loop is made on.** The earlier plans chose on the validation KL at a run's own count; for a mask
  whose count sits a little under K that is not the quantity the test scores.
- A run's trained numbers are counted in its `final.json` (`trained_parameters`).

Checked on the laptop with a two-layer model: the probe leaves the run bit-for-bit unchanged (same checkpoint with
and without it); its own pass gives the same KL and counts as the evaluation; the digest's three re-computed
numbers are checked on every build. The first runs on a GPU are a 100-step check of three arms (below), read
before round 1 is launched.

Not done as the brief words it: the brief asks for the tools to be tested "on one existing run". No existing run
has a `metrics.parquet`, so the test is the 100-step check instead.

Cost: $0 (the check is counted in round 1).

## Round 1: diagnosis (27 Nov)

### What is known before it

Qwen3-0.6B, seed 42, validation KL of the runs of 26 Nov (at each run's own count, 400 contexts):

| Share | Top-k + correction | Mask alone | Joint |
|---|---|---|---|
| 1% | 0.557 | 1.445 | 0.471 |
| 5% | 0.306 | 0.612 | 0.294 |
| 30% | 0.087 | 0.079 | 0.063 |

At 5% the mask-alone run does not keep 154 neurons in every layer: it keeps 92 to 277 (most in layers 16 to 21).
The joint run's split is different again (81 to 271, more in the last six layers).

### Competing explanations

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| A | Optimisation | The correction (58.8M numbers) fits within the first few hundred steps and absorbs the error; the thresholds (86,016 numbers) then get little consistent gradient and stop near their starting values. | In the joint run the thresholds reach 90% of their final movement before the re-mixing matrix does, move less than half as far as in the mask-alone run, and their half-batch gradient agreement falls towards 0.5. The finished mask's thresholds, fixed under a trained correction, beat both the baseline and the joint run. | The thresholds move as far as in the mask-alone run; the fixed-mask run is no better than the baseline. |
| B | What the model class can express | With a bypass from the MLP's input, each replaced layer is mostly a linear map; the kept neurons add little, so no selection can matter much at low shares. | The bypass carries a larger share of each layer's output at 1% and 5% than at 30%. The correction with no neuron kept is within a factor of 2 of the 5% baseline, and random neurons under the correction are within 15% of it. Without the bypass the joint arm leads its own baseline by 15% or more. | No-neuron and random runs are far above the baseline; the lead without the bypass is as small as with it. |
| C | What the mask's gain is made of | The mask-alone gain is its split of K across layers, which top-k can copy; inside a layer it ranks as top-k does. Under a correction that split matters little, or is the wrong one. | In the mask-alone run over 0.9 of kept neurons are inside the top c magnitudes of their token and layer (c the number kept there). Top-k under the learned split with the correction matches the joint run. | That share is under 0.7; top-k under the learned split is within 3% of the uniform baseline. |
| D | The scoring | The count is held at K only on average over tokens, sits under K at the end, and is brought to exactly K at scoring by one scale on all thresholds; the correction was trained at another scale. | The scale differs from 1 by more than 2% and KL at exactly K differs from KL at the run's own count by more than 2%. | Both within 2%. |
| E | Training length | Every arm is still improving at 5,000 steps; the ordering is an artefact of where training stops. | Validation KL still falling by more than 1% over the last 10% of steps in the baseline and the joint run. | Flat. |

### Experiment

Seed 42, Qwen3-0.6B, 5,000 steps, every rate as the report of 26 Nov kept it (no tuning in this round: it is a
diagnosis, and no claim against the baseline is made from it). Configs: `configs/improve-r1/` (16 runs), written by
`scripts/derive_improve.py round1`; each run's hypothesis and predictions are in `runs/<id>/hypothesis.md`.

- At 1%, 5% and 30%: the tuned baseline, the mask alone and the joint arm again, with the probe (9 runs). These
  give A, D and E directly, and B's and C's measurements.
- At 5%, seven more:
  - `il06-maskfrozen-rcorr`: the finished mask's thresholds, fixed, with the correction trained on them (A against B and C);
  - `il06-none-rcorr` (K = 0) and `il06-random-rcorr`: the correction with no neurons, and with 154 random neurons a layer (B);
  - `il06-topk-remix` and `il06-joint-remix`: both arms with the bypass removed (B);
  - `il06-topk-maskalloc-rcorr` and `il06-topk-jointalloc-rcorr`: top-k under the mask-alone run's and the joint
    run's split of K across layers, with the correction (C).

Before them, the full-size check: `configs/improve-check/`, 100 steps of the three arms with the probe on one
machine. It passes if every file is written, the digest builds, and the probe takes under 10% of the run.

### Cost quoted before renting

16 runs at about 50 minutes each (40 of training at 0.48 s a step, the rest scoring and the probe): about 13
GPU-hours. On 8 machines of 2 runs each, with about 12 minutes of set-up a machine: about 15 machine-hours, **$7**
at $0.45 an hour. The check: one machine for about 25 minutes, **$0.20**. Under the $30 line, so it proceeds.

### The full-size check (27 Nov, 21:28 to 21:49 UTC)

Passed. One RTX 4090, commit 2720d67, 100 steps of the three arms at 5%: every run wrote `metrics.parquet`,
`final.json` with `validation_at_k` and `trained_parameters`, and its digest built with the three re-computed
numbers agreeing. A light point of the probe takes 0.3 s and a deep point 6 to 7 s, so a 5,000-step run (141 light
points, 14 deep) spends about 145 s in the probe, about 6% of the run (limit 10%). In the 100-step check itself
nearly every point is a deep one, so its own digests flag the probe as over 10%; that flag is expected there.
Trained numbers: 58,748,928 for the correction, 86,016 for the thresholds, 58,834,944 for the joint arm.
Cost: $0.17. The machine was destroyed after its three runs were verified on the laptop.

Round 1 was launched at 21:56 UTC on eight machines from commit 2ae144e.

### A sixth explanation, written at 23:30 UTC while two runs were still training

Written after reading 14 digests and before `il06-maskfrozen-rcorr-K4312-s42` and `il06-random-rcorr-K4312-s42`
had finished (the first failed at its first step for lack of GPU memory and was started again at 23:26 UTC).

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| F | What the model class wants | Once the correction re-aims what the kept neurons write (its re-mixing matrix moves far from the identity), the best selection is close to magnitude ranking, as for a dictionary with a trained decoder. The thresholds start far from it (every neuron kept on the same share of tokens: at step 0 only 0.65 of kept neurons are inside the top c magnitudes of their token and layer) and creep towards it under gradients that are noise at the batch size (half-batch sign agreement 0.50 at every deep point). | The joint run's kept set moves towards top-k during training (observed: overlap with top-k 0.29 to 0.50, share inside own-count top-k 0.65 to 0.76) while the mask-alone run's does not (0.63 to 0.66). **Prediction for the run still training:** the finished mask's thresholds, fixed under a trained correction, are worse than the uniform top-k baseline, not better. | The fixed-mask run beats the baseline. |

### Result (all 16 runs; validation KL at exactly K, 592 contexts, seed 42)

| Share | Top-k + correction | Mask alone | Joint | Joint against baseline |
|---|---|---|---|---|
| 1% | 0.557 | 1.44 | 0.473 | 15.2% lower |
| 5% | 0.309 | 0.611 | 0.297 | 4.0% lower |
| 30% | 0.0875 | 0.0793 | 0.0632 | 27.8% lower |

The nine runs that repeat arms of 26 Nov give the same test KL to four figures (for example 0.3070 and 0.2952 at
5%), so the probe does not change a run at full size.

At 5%, the seven further runs:

| Run | Validation KL at K | Against its baseline |
|---|---|---|
| The correction with no neuron kept (`il06-none-rcorr-K0-s42`) | 1.56 | 404% above the 5% baseline |
| 154 random neurons a layer (`il06-random-rcorr`) | 1.45 | 368% above |
| Top-k, no bypass (`il06-topk-remix`) | 0.334 | 8.0% above |
| Joint arm, no bypass (`il06-joint-remix`) | 0.321 | 3.9% below top-k with no bypass |
| The finished mask's thresholds, fixed (`il06-maskfrozen-rcorr`) | 0.314 | 1.4% above (its count drifted to 26% over K in training) |
| Top-k under the mask-alone run's split (`il06-topk-maskalloc-rcorr`) | 0.312 | 0.8% above |
| Top-k under the joint run's split (`il06-topk-jointalloc-rcorr`) | 0.302 | 2.3% below |

What each explanation's test showed:

- **A (thresholds starved by the correction): refuted.** In the joint runs the thresholds move as far as with no
  correction (1.08 against 1.15 of their starting size at 5%) and finish moving before the re-mixing matrix does.
  The finished mask's thresholds under a trained correction are no better than uniform top-k.
- **B (the bypass makes the selection irrelevant): refuted.** The bypass is worth 8%. The joint arm leads its
  baseline by 4% with the bypass and without it. With no neuron kept the correction reaches 1.56 nats, and with
  random neurons 1.45: the kept neurons carry the result.
- **C (the gain is the split of K across layers): half.** The joint run's split, given to top-k, yields 2.3% of
  the joint arm's 4.0%. The mask-alone run's split yields nothing.
- **D (the scoring): refuted.** The scale that brings a joint run to exactly K is 0.995 at every share, and its KL
  at exactly K equals its KL at its own count.
- **E (training length): true.** Every run but the 30% baseline is still improving at step 5,000, by 1% to 3% per
  500 steps. On the probe batch the 5% baseline is at 0.435 at step 1,450, 0.375 at step 2,700 and 0.294 at step
  5,000: most of its final quality arrives as the rate decays.
- **F (the correction wants magnitude ranking; written before the last two runs): supported, not shown.** Its
  prediction for the fixed-mask run was "worse than the baseline, not better". It is not better (1.4% above on
  validation, 2.0% on test), which one seed cannot tell from level, and the run's count left K. The observation F
  rests on stands: with a correction the kept set moves towards top-k during training (share of kept neurons
  inside own-count top-k 0.65 to 0.76 at 5%, with the bypass and without it), and with no correction it does not.

Two things the round found that no explanation asked about:

- **Gradients are noise at this batch size, for both kinds of trained number.** The thresholds' gradient has the
  same sign on the two halves of the probe batch 50.0% of the time from step 50 on, with a correction and without
  one. The correction's gradient has a cosine of 0.08 to 0.15 between the halves early and 0.01 at the end.
- **Sensible selections share one curve.** Uniform top-k, the joint thresholds, top-k under either learned split
  and the fixed mask at its own count are within a few percent of each other at steps 1,450, 2,700 and 5,000. The
  correction and its 5,000 noisy steps set the level; the selection moves it by a few percent at 5%.

### Cross-run table (final values; the columns are named in `runs/SCHEMA.md`)

| run | validation KL at K | against baseline | falling at the end | selection at 90% (step) | re-mixing at 90% (step) | selection moved | overlap with top-k | inside own-count top-k | overlap with reference mask | bypass share | kept-neuron share | re-mixing change | half-batch sign agreement | scale for exactly K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| il06-joint-K25816-s42 | 0.0632 | -27.8% | -1.7% | 2200 | 2100 | 0.464 | 0.699 | 0.897 | 0.687 | 0.0126 | 0.604 | 2.03 | 0.500 | 0.995 |
| il06-joint-K4312-s42 | 0.297 | -4.0% | -2.5% | 1550 | 2000 | 1.08 | 0.504 | 0.758 | 0.278 | 0.0592 | 0.605 | 16.5 | 0.500 | 0.995 |
| il06-joint-K868-s42 | 0.473 | -15.2% | -1.3% | 1900 | 2600 | 0.943 | 0.343 | 0.641 | 0.171 | 0.0759 | 0.523 | 16.3 | 0.507 | 0.995 |
| il06-joint-remix-K4312-s42 | 0.321 | -3.9% | -2.6% | 1650 | 2450 | 0.964 | 0.519 | 0.756 | 0.317 | 0 | 0.610 | 18.7 | 0.499 | 0.989 |
| il06-mask-K25816-s42 | 0.0793 | -9.5% | -1.8% | 1950 | - | 0.494 | 0.689 | 0.886 | - | 0 | 0.593 | - | 0.502 | 0.995 |
| il06-mask-K4312-s42 | 0.611 | +97.5% | -1.2% | 1800 | - | 1.15 | 0.430 | 0.655 | - | 0 | 0.557 | - | 0.503 | 0.989 |
| il06-mask-K868-s42 | 1.44 | +158.6% | +0.5% | 2300 | - | 1.33 | 0.299 | 0.539 | - | 0 | 0.481 | - | 0.508 | 0.995 |
| il06-maskfrozen-rcorr-K4312-s42 | 0.314 | +1.4% | -0.8% | - | 2000 | - | 0.449 | 0.694 | 0.424 | 0.0615 | 0.610 | 17.8 | - | 1.18 |
| il06-none-rcorr-K0-s42 | 1.56 | +404.4% | -0.5% | - | 2550 | - | 0 | 0 | - | 0.227 | 4.70e-07 | 6.87 | - | 1.00 |
| il06-random-rcorr-K4312-s42 | 1.45 | +368.3% | -1.4% | - | 2700 | - | 0.0257 | 0.0502 | - | 0.203 | 0.132 | 14.5 | - | 1.00 |
| il06-topk-jointalloc-rcorr-K4312-s42 | 0.302 | -2.3% | -2.3% | - | 2050 | - | 0.724 | 1.00 | - | 0.0600 | 0.609 | 17.6 | - | 1.00 |
| il06-topk-maskalloc-rcorr-K4312-s42 | 0.312 | +0.8% | -2.9% | - | 2000 | - | 0.770 | 1.00 | - | 0.0615 | 0.606 | 17.7 | - | 1.00 |
| il06-topk-rcorr-K25816-s42 | 0.0875 | - | +0.8% | - | 2150 | - | 1.00 | 1.00 | - | 0.0115 | 0.609 | 2.14 | - | 1.00 |
| il06-topk-rcorr-K4312-s42 | 0.309 | - | -2.5% | - | 2150 | - | 1.00 | 1.00 | - | 0.0615 | 0.601 | 17.6 | - | 1.00 |
| il06-topk-rcorr-K868-s42 | 0.557 | - | -1.5% | - | 2550 | - | 1.00 | 1.00 | - | 0.0803 | 0.516 | 19.3 | - | 1.00 |
| il06-topk-remix-K4312-s42 | 0.334 | +8.0% | -1.0% | - | 2350 | - | 1.00 | 1.00 | - | 0 | 0.597 | 20.6 | - | 1.00 |

### Decision

Nothing from round 1 is kept as a method: it was a diagnosis. Round 2 follows F (start the selection at magnitude
ranking), G (retune the joint arm), E (twice the steps for both arms) and H (what the 30% lead is).

### Untested assumptions after round 1

- That a win of 15% exists at 5% and 10% for any selection under this correction at this training length.
- That the correction's rate chosen for top-k (1e-4 at 5%) is also right for the joint arm.
- That 5,000 steps of 8 contexts is a length at which the arms' order is settled.
- That the result at seed 42 holds at seeds 0 and 1.
- That the half-batch penalty on Qwen3-1.7B does not matter (not looked at yet).

### Cost

$7.37 for the eight machines (the check included), against $7.20 quoted. Two machines ran an hour longer than
planned: one for the random-selection run, whose draw on the CPU doubled its time, and one for the fixed-mask run
again after it ran out of GPU memory at its first step (fixed: the probe now frees cached memory after a deep
point). Account credit after round 1 and the round 2 check: $177.22 of $187.04, with round 2's machines running.

## Round 2: start the selection at magnitude ranking; retune and lengthen the joint arm

Written at 23:45 UTC on 27 Nov, after the postmortems of 14 of round 1's 16 runs and before the other two
(`il06-maskfrozen-rcorr-K4312-s42`, `il06-random-rcorr-K4312-s42`) had finished. Round 1's result section above is
filled in when they have; nothing in this plan depends on them except explanation F's second test.

### What round 1 left standing

Refuted at 5%: A (the thresholds are not starved: they move as far as with no correction), B (the bypass is worth
8%, and the mask's lead is 4% with it and without it), D (the scale for exactly K is 0.995). C is half right: the
joint run's split of K across layers gives 2.3% of its 4.0%, and the mask-alone run's split gives nothing. E is
true: every arm but the 30% baseline is still improving at the end, by 1% to 3% per 500 steps.

### Competing explanations for the small lead at 5%

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| F | What the model class wants | Under a re-mixing matrix the best selection is near magnitude ranking; the thresholds start far from it and creep towards it under noisy gradients. | A selection that starts at magnitude ranking and learns from there ends below the joint arm (0.297) and at least 5% below the baseline (0.309): a trained scale inside top-k, thresholds measured in the layer's cut-off, one threshold a layer. Its share of kept neurons inside own-count top-k stays above 0.9. | These runs end at the baseline (within 2%) or above it: magnitude ranking is already what the correction wants and there is nothing to learn from that start, or the selection gradient is too noisy to learn it in 5,000 steps. |
| G | Optimisation of the joint arm | The joint arm's threshold rate (0.1) was chosen for the mask alone. With a correction that needs thousands of steps, thresholds at that rate random-walk; a lower rate would let them settle. | The joint arm at threshold rate 0.03 or 0.01 is at least 5% below the joint arm at 0.1, and its kept set changes less per 100 steps at the end. | Within 2% of the joint arm at 0.1. |
| E | Training length | The ordering at 5,000 steps is set by where the cosine schedule stops, not by the methods. | At 10,000 steps both arms are more than 5% lower than at 5,000, and the joint arm's lead over the baseline changes (it widens if the thresholds need longer than the correction, closes if the baseline was further from done). | Both within 2% of their 5,000-step values. |
| H | What the 30% lead is | At 30% the joint arm ranks almost as top-k does (0.90 inside own-count top-k), so its 28% lead is its split of K across layers, which top-k can be given. | Top-k under the joint run's split at 30%, with the correction, is within 5% of the joint run (0.0632). | It is nearer the uniform baseline (0.0875): the lead is the count varying by token, or the choice of neurons. |

Lead a of the brief (start from the trained baseline, so the new selection cannot be worse at step 0) is run as
one pair: the finished 5% baseline continued for 5,000 more steps, and the same start with a trained scale inside
top-k. Whatever the warm start gains, the baseline gets the same.

### Experiment

Seed 42, Qwen3-0.6B, the correction at 1e-4 as the baseline's pilots chose it at 5% (1e-5 at 30%). Configs:
`configs/improve-r2/` (14 runs), written by `scripts/derive_improve.py round2`.

| Run | What changes, against what | Tests |
|---|---|---|
| `il06-scaled-lr0.003`, `-lr0.01`, `-lr0.03` (K4312) | The baseline with one trained scale per neuron inside each layer's top-k (the scale's log trained at that rate, from 0); exactly 154 a layer at every token, no multiplier | F |
| `il06-scaled-jointalloc-lr0.01` | The same under the joint run's split of K across layers | F with C's half |
| `il06-joint-layerthr` | The joint arm with one threshold a layer (28 numbers) in place of one a neuron: magnitude ranking, a learned split, a count that varies by token | F |
| `il06-joint-cut-lr0.02`, `-lr0.005` | The joint arm with thresholds measured in the layer's cut-off, all starting at 1: it starts as a magnitude cut-off per layer and may leave it | F |
| `il06-joint-thr0.03`, `-thr0.01` | The joint arm at a lower threshold rate | G |
| `il06-topk-rcorr-10k`, `il06-joint-10k` | Both arms at 10,000 steps (a second pass over the training contexts) | E |
| `il06-topk-rcorr-warm`, `il06-scaled-warm-lr0.01` | The finished baseline continued 5,000 steps; the same start with a trained scale | lead a |
| `il06-topk-jointalloc-rcorr-K25816` | Top-k under the joint run's split at 30% | H |

A run of this round is compared at exactly K on the 592 validation contexts with the baseline of the same length
and start: `il06-topk-rcorr-K4312-s42` for the 5,000-step runs, `il06-topk-rcorr-10k` for the 10,000-step one,
`il06-topk-rcorr-warm` for the warm start. No rate of the correction is tuned in this round and no claim against
the baseline is made from it: a change that passes here is tuned fairly, with the same grid for the baseline,
before it counts.

The count is not held by the multiplier in the five `scaled` runs: top-k holds it exactly at every token. Rule 6 of
the brief asks for evidence before the multiplier is dropped. The evidence is round 1's
`il06-topk-jointalloc-rcorr-K4312-s42`: with the count exact at every token it is within 1.8% of the joint arm,
so the count varying by token (standard deviation 701 around 4,312) is not where the joint arm's lead comes from.

Before them, a full-size check of the four new kinds of run for 100 steps (`configs/improve-check2/`).

### Cost quoted before renting

14 runs: 12 of about 50 minutes and 2 of about 95 minutes, 13 GPU-hours. On 8 machines, with set-up: about 15
machine-hours, **$8** at $0.50 an hour (the cheaper machines ran out in round 1). The check: **$0.20**.

## Amendment 1 received (28 Nov, 00:35 UTC, while round 2 was training)

The lead author amended the brief (appended to it as "Amendment 1"). Round 2 is not interrupted and is read under
the brief as it stood when it was launched; its 10,000-step pair is the first evidence for B4. From round 3:

**The settings change.** Counts per layer per token replace shares:

| Count per layer | K (28 layers) | Share of a Qwen3-0.6B layer (3,072) | Share of a Qwen3-1.7B layer (6,144) |
|---|---|---|---|
| 32 | 896 | 1.04% | 0.52% |
| 64 (main) | 1,792 | 2.08% | 1.04% |
| 128 | 3,584 | 4.17% | 2.08% |
| 256 | 7,168 | 8.33% | 4.17% |

30% stays as one reference cell on seed 42. Done is now: beats the fairly tuned baseline at 64 and 128 per layer on
both models over three seeds, and is not worse on average at 32 and 256.

**Why, as I read the amendment:** round 1 compared arms that were all still improving, at one seed, with no
measured noise, and read differences of a few percent as effects. The amendment puts the training set-up first
(part B): the paired noise, a gradient-agreement measure that is not sign agreement, the batch size, learning
curves to convergence, and the bypass check at the new counts. No new method is tried until B is done. Verdicts
(part C) are given only at matched tokens with both arms' final slopes stated.

**What it changes in the work already done:**

- Round 1's effects are to be re-read against the paired noise once B1 has measured it, and those under three
  times the spread marked unconfirmed. A provisional reading from the three seeds of 26 Nov (seed and data order
  change together there): at 5% the baseline's test KL has a standard deviation of 1.4% of its mean (0.3070,
  0.3096, 0.3157) and the joint arm's 2.4%. Three times the baseline's spread is 4.3%. On that reading the
  following round 1 differences at 5% are **not distinguishable**: the joint arm's 4.0% lead, the joint split's
  2.3%, the mask-alone split's 0.8%, the fixed mask's 1.4%, and the joint arm's 3.9% lead without the bypass. The
  bypass's 8.0% and everything measured in hundreds of percent stand. This is replaced by B1's own numbers.
- The half-batch sign agreement of round 1 ("gradients are noise") is withdrawn as a measure: it read 50% in runs
  that trained well. B2 replaces it.
- Round 2's `scaled` runs drop the multiplier. Candidate D1 keeps it, so those runs are not D1; they are read as
  what they are.
- The skill has the new section "Check the training set-up first".

**Cost:** B is quoted to the lead author before anything of it is launched (part F).

## Section F replaced (28 Nov, 00:50 UTC): no waiting for approval

The lead author replaced the amendment's section F and the brief's budget section: no approval is waited for; each
round gets one line with its planned cost and is launched; machines are shut down as soon as their runs finish; a
run that fails twice for the same reason is not tried a third time; three families without progress no longer
ends the loop; the loop ends when the method is done as section A defines it, or at the cap.

**The cap is blank in the text as it arrived (`$[CAP]`).** I read it as the account's remaining credit, which is
what the lead author's first instruction named ("use the remaining budget in vast.ai"): **$177.22 at 00:28 UTC**,
round 2's machines included. A round is shrunk or not launched if it would take the credit under **$5**, so that
no machine is running when the account empties. This is my reading and the first thing to correct if it is wrong.
The $30 line of "How the budget is read" above no longer applies.

The quote for part B that was sent for approval at 00:45 UTC ($19, up to $33 with the 8x runs) stands as its
planned cost; B's first wave is launched without waiting.

## New skill text, the cap, and the state file (28 Nov, 00:55 UTC)

- The lead author replaced the repo's `experiment-improvement-loop` skill. New in it: the state file
  (`plans/archive/2026-11-27-improvement-loop-state.md`, kept under 40 lines and re-read after any break), the set-up checks
  as part of the procedure, verdicts only at matched tokens and above the noise, and the no-approval rules. The
  section "In this repository" that I had added to the old copy is gone with the replacement.
- **The hard cap is $200 from now**, set by the lead author. The account held $275.72 at 00:51 UTC (it was topped
  up), so launching stops when a round would take the credit under $75.72. This replaces my reading of the blank
  cap in the entry above.
- **The lead author also asked for the brief to be replaced by an attached file, which I could not find.** The
  folder held the skill only; the one file named `...-brief.md` on this laptop dates from 12:38 on 27 Nov, before
  the amendment, and has neither section A nor section F. The brief in force is therefore the one in this repo
  with Amendment 1 and the replaced section F, with the cap written into it.
- Pushed to `origin` for the first time, on the lead author's instruction.

## Part B (Amendment 1): the training set-up

Planned cost $19, up to $33 if runs at 8 times the tokens are needed. Wave 1 (16 runs, $7.50) and B2 ($0.30) were
launched at 00:59 UTC on 28 Nov. Results are entered here as they arrive.

### B2. Gradient agreement (28 Nov, 01:15 UTC; no training; cost $0.20)

`scripts/gradient_agreement.py` on round 1's step-5,000 checkpoints at 5% (154 a layer): the KL gradient on 64
batches of 8 training contexts, read in an order other than the training one. Cosine between the mean gradients of
two disjoint groups of g batches (mean over 32/g pairs of groups):

| Checkpoint | Trained numbers | g = 1 | 2 | 4 | 8 | 16 | 32 | Entries exactly zero, one batch |
|---|---|---|---|---|---|---|---|---|
| Baseline, the correction | 58,748,928 | 0.045 | 0.091 | 0.182 | 0.299 | 0.457 | 0.628 | 0 |
| Joint arm, the correction | 58,748,928 | 0.041 | 0.079 | 0.150 | 0.247 | 0.386 | 0.542 | 0 |
| Mask alone, the thresholds | 86,016 | 0.012 | 0.026 | 0.051 | 0.090 | 0.157 | 0.264 | 0.250 |
| Joint arm, the thresholds | 86,016 | 0.016 | 0.028 | 0.058 | 0.112 | 0.202 | 0.336 | 0.185 |

What it says, at the end of training:

- There is a direction under the noise for both kinds of trained number, and the cosine grows with the group as
  one signal under independent noise would (g x / (1 + g x), with x about 0.045 for the correction and 0.012 to
  0.016 for the thresholds). Round 1's "gradients are noise" is corrected to: **one batch of 8 contexts carries a
  signal about a twentieth of its noise in power for the correction and about a seventieth for the thresholds**.
- The thresholds' gradient is three to four times noisier than the correction's at the same batch. A quarter to a
  fifth of thresholds get no gradient at all from one batch; with 32 batches, under 1%.
- A batch four times larger would raise the correction's agreement from 0.045 to about 0.18. Whether that buys a
  better run at the same tokens is what B3 measures; this table is a diagnostic, not the criterion.

**Something this read was not looking for.** The KL on these training contexts, which each run had seen exactly
once, is 0.253 for the baseline and 0.247 for the joint arm, against 0.294 and 0.289 on the probe batch and 0.31
and 0.30 on the validation rows. The mask alone shows no such gap (0.597 against 0.600). So **the correction has
partly memorised its 40,000 training contexts after a single pass** (about 14% lower KL on them). Runs of more than
one pass will widen that. B4's longer runs should read fresh text, not the same contexts again; round 2's
10,000-step pair (two passes) is the direct check.

## Round 2: result (28 Nov, 02:05 UTC; all 14 runs, postmortems and index lines written)

Read under the brief as it stood when the round was launched (5% of neurons, 5,000 steps, seed 42). Under
Amendment 1 none of this is a verdict on a method: every run is one seed, most are under-trained, and the paired
noise is not measured yet (B1 is training). Validation KL at exactly K; the 5,000-step baseline is 0.309 and the
old joint arm 0.297.

| Run | Validation KL | Against its baseline | Final slope (last 10% of steps) | Test KL |
|---|---|---|---|---|
| Thresholds in the layer's cut-off, rate 0.005 | 0.269 | 13.0% lower | -0.95% (baseline -2.51%) | 0.2665 |
| Thresholds in the layer's cut-off, rate 0.02 | 0.277 | 10.4% lower | -3.31% | 0.2749 |
| One threshold a layer (28 numbers) | 0.281 | 9.0% lower | -1.64% | 0.2799 |
| Joint arm, threshold rate 0.03 | 0.284 | 8.3% lower | -2.07% | 0.2808 |
| Joint arm, threshold rate 0.01 | 0.287 | 7.1% lower | -3.51% | 0.2865 |
| Scale inside top-k, rate 0.003 | 0.319 | 3.1% higher | -2.83% | 0.3159 |
| Scale inside top-k, rate 0.01 | 0.339 | 9.6% higher | -0.95% | 0.3371 |
| Scale inside top-k, rate 0.03 | 0.360 | 16.4% higher | -3.39% | 0.3559 |
| Scale inside top-k under the joint run's split | 0.324 | 7.3% above top-k under that split | -2.57% | 0.3234 |
| Baseline, 10,000 steps | 0.285 | 7.8% below the 5,000-step baseline | -4.27% | 0.2830 |
| Joint arm, 10,000 steps | 0.274 | 3.8% below the 10,000-step baseline | -3.80% | 0.2700 |
| Baseline continued from its own end (warm start) | 0.315 | 1.8% above the run it started from | -1.16% | 0.3116 |
| Scale inside top-k, same warm start | 0.327 | 4.0% above the warm-started baseline | -0.31% | 0.3241 |
| 30%: top-k under the joint run's split | 0.0718 | 17.9% below the uniform 30% baseline | -2.6% (baseline +0.8%) | 0.0719 |

What each explanation's test showed, with the caution above:

- **F (start the selection at magnitude ranking): supported, in the form that keeps the multiplier.** Thresholds
  measured in the layer's cut-off end 10% to 13% below the baseline and lead it at matched steps from step 220 on
  (0.381 against 0.435 at step 1,450; 0.316 against 0.375 at step 2,700). One threshold a layer, which can only
  rank by magnitude, ends 9% below with 28 trained numbers. The form without a multiplier, a trained scale inside
  a fixed-count top-k, is worse than the baseline at every rate, and worse the further the scales move.
- **G (the joint arm's threshold rate): a small effect.** Rates 0.03 and 0.01 are 3% to 5% below the old joint arm
  at 0.1, inside the provisional noise for one seed. In the cut-off form the lower rate is also the better one.
- **E (length): the old joint arm's lead does not depend on it.** At 10,000 steps both arms are 7.7% to 7.8%
  lower and the lead is 3.8% (4.0% at 5,000 steps). Both are still improving, more steeply than at 5,000 steps.
  **In the second pass validation KL is above training KL** (by 10.6% and 7.8%; it was 4.0% and 2.5% below in the
  first pass): the correction remembers the 40,000 contexts, as B2 found.
- **H (the 30% lead is the split): two thirds of it.** Top-k under the joint run's split is 17.9% below the
  uniform baseline at 30%; the joint run is 27.8% below.
- **Lead a (warm start): not testable under this schedule.** Warming the rate up again from a finished run
  returns the baseline to where it was (1.8% worse); nothing can be read from the pair.

### Cross-run table, round 2 (final values)

| run | validation KL at K | against baseline | falling at the end | selection at 90% (step) | re-mixing at 90% (step) | selection moved | overlap with top-k | inside own-count top-k | overlap with reference mask | bypass share | kept-neuron share | re-mixing change | half-batch sign agreement | scale for exactly K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| il06-topk-rcorr-K4312-s42 | 0.309 | - | -2.5% | - | 2150 | - | 1.00 | 1.00 | - | 0.0615 | 0.601 | 17.6 | - | 1.00 |
| il06-joint-K4312-s42 | 0.297 | -4.0% | -2.5% | 1550 | 2000 | 1.08 | 0.504 | 0.758 | 0.278 | 0.0592 | 0.605 | 16.5 | 0.500 | 0.995 |
| il06-joint-10k-K4312-s42 | 0.274 | -3.8% | -3.8% | 2800 | 4200 | 1.33 | 0.492 | 0.769 | 0.272 | 0.0744 | 0.591 | 24.1 | 0.503 | 0.997 |
| il06-joint-cut-lr0.005-K4312-s42 | 0.269 | -13.0% | -1.0% | 900 | 2050 | 0.249 | 0.658 | 0.887 | 0.303 | 0.0587 | 0.608 | 16.5 | 0.499 | 0.996 |
| il06-joint-cut-lr0.02-K4312-s42 | 0.277 | -10.4% | -3.3% | 1100 | 2050 | 0.444 | 0.570 | 0.825 | 0.288 | 0.0592 | 0.609 | 16.9 | 0.501 | 0.997 |
| il06-joint-layerthr-K4312-s42 | 0.281 | -9.0% | -1.6% | 340 | 1950 | 0.344 | 0.626 | 1.00 | 0.300 | 0.0597 | 0.609 | 17.3 | 0.714 | 0.992 |
| il06-joint-thr0.01-K4312-s42 | 0.287 | -7.1% | -3.5% | 1150 | 2150 | 0.435 | 0.495 | 0.727 | 0.291 | 0.0602 | 0.606 | 16.6 | 0.500 | 0.985 |
| il06-joint-thr0.03-K4312-s42 | 0.284 | -8.3% | -2.1% | 1800 | 2200 | 0.655 | 0.541 | 0.785 | 0.298 | 0.0576 | 0.612 | 16.6 | 0.504 | 1.00 |
| il06-scaled-jointalloc-lr0.01-K4312-s42 | 0.324 | +4.8% | -2.6% | 3550 | 2000 | 0.777 | 0.573 | 0.795 | - | 0.0598 | 0.601 | 17.5 | 0.504 | 1.00 |
| il06-scaled-lr0.003-K4312-s42 | 0.319 | +3.1% | -2.8% | 3400 | 2100 | 0.238 | 0.818 | 0.900 | - | 0.0618 | 0.598 | 17.7 | 0.500 | 1.00 |
| il06-scaled-lr0.01-K4312-s42 | 0.339 | +9.6% | -0.9% | 3550 | 2150 | 0.858 | 0.617 | 0.763 | - | 0.0613 | 0.590 | 17.4 | 0.502 | 1.00 |
| il06-scaled-lr0.03-K4312-s42 | 0.360 | +16.4% | -3.4% | 3350 | 2200 | 2.42 | 0.576 | 0.731 | - | 0.0629 | 0.589 | 17.7 | 0.501 | 1.00 |
| il06-scaled-warm-lr0.01-K4312-s42 | 0.327 | +4.0% | -0.3% | 3500 | 1500 | 0.871 | 0.625 | 0.769 | - | 0.0844 | 0.577 | 27.4 | 0.501 | 1.00 |
| il06-topk-jointalloc-rcorr-K25816-s42 | 0.0718 | -17.9% | -2.6% | - | 2150 | - | 0.779 | 1.00 | - | 0.0123 | 0.605 | 2.19 | - | 1.00 |
| il06-topk-rcorr-10k-K4312-s42 | 0.285 | -7.8% | -4.3% | - | 4350 | - | 1.00 | 1.00 | - | 0.0771 | 0.580 | 24.5 | - | 1.00 |
| il06-topk-rcorr-warm-K4312-s42 | 0.315 | +1.8% | -1.2% | - | 1500 | - | 1.00 | 1.00 | - | 0.0842 | 0.585 | 27.6 | - | 1.00 |

### Decision

No method is kept or dropped on this evidence alone (Amendment 1, B and C). What goes forward to be tested at 64
a layer once part B has fixed the set-up:

1. Thresholds measured in the layer's cut-off, at the low rate (0.005), with the multiplier.
2. One threshold a layer: the learned split with the count free to vary by token (a form of candidate D2).
3. Candidate D1 as the amendment words it (a scale inside each layer's ranking, the multiplier kept, the split
   learned). Round 2's `scaled` runs are not D1: they fix the count in every layer and have no multiplier. They
   warn that the scale's gradient estimate used here does harm; D1 will need the cut-off form's estimate or
   another.

For B4: longer runs must read fresh text, and a warm start must not warm the rate up again.

### Untested assumptions after round 2

- That the 10% to 13% of the cut-off form survives three seeds, 64 a layer, and training to convergence.
- That the gain of the cut-off form is its start, not its count varying by token or its learned split (the three
  are not separated: the fixed-count scale differs from it in all of them).
- That a win of 15% exists at 64 and 128 a layer.
- That results on Qwen3-0.6B carry to Qwen3-1.7B, and that its half-batch penalty does not matter.

### Cost

Round 2: $6.69 of machine time on nine machines (from the ledger: price times hours), and $0.19 for its check:
$6.88 against $8.20 quoted. One machine failed its set-up and was replaced ($0.06); the replacement waited 22
minutes for a commit before it could be shipped to ($0.16).

### Wave 1 (28 Nov, 00:59 to 02:47 UTC): B1, B3, the mask's rate, B6

16 runs at 64 neurons a layer (K = 1,792, 2.08% of a layer) unless said, seed 42, 5,000 updates of 8 contexts unless
said, the correction at 1e-4 unless said. All 16 have a digest, a postmortem and an index line. Cost
$6.88 against $7.50 planned. Test KL was read with validation KL in this wave because B1 asks
for both; nothing was chosen on it.

#### B1. Paired noise

| Arm | Reference | Only the seed changed | Only the data order changed |
|---|---|---|---|
| Baseline, validation KL at K | 0.4345 | 0.4345 (0.0%) | 0.4406 (+1.4%) |
| Baseline, test KL at K | 0.4325 | 0.4325 (0.0%) | 0.4385 (+1.4%) |
| Joint arm, validation KL at K | 0.3793 | 0.3793 (0.0%) | 0.3782 (-0.3%) |
| Joint arm, test KL at K | 0.3786 | 0.3786 (0.0%) | 0.3796 (+0.3%) |

- **The seed alone changes nothing,** to four figures, in either arm: nothing in these runs draws random numbers
  (the correction starts at the identity and zero, thresholds start from calibration, top-k is a rule).
- **The data order moves the baseline by 1.4% and the joint arm by 0.3%.** The spread used from here on is the
  larger, **1.4%**. Until three-seed means exist, a single-seed difference under three times it, **4.3%**, is "not
  distinguishable"; for three-seed means the line is twice it, 2.9%. It is one pair for each arm, so the spread
  itself is known roughly; the three seeds of 26 Nov at 5% gave the same 1.4% for the baseline.
- The probe batch (8 contexts) is much noisier than the validation rows (592 contexts): the two joint runs that
  differ by 0.3% on validation differ by 8% on the probe batch at the last step. End-of-run comparisons use
  validation; the probe is for the shape of a curve.
- A layer read alone (`single_layer_kl`) is not stable between the two baseline runs (layer 1: 0.555 against
  0.07). It is not used to compare runs from here on.

#### Rounds 1 and 2 re-read against 4.3%

**Not distinguishable, marked unconfirmed** (all single-seed, at 5%):

| Round | Difference | Size |
|---|---|---|
| 1 | The old joint arm below the baseline | 4.0% |
| 1 | The joint arm below top-k, both without the bypass | 3.9% |
| 1 | Top-k under the joint run's split below uniform top-k | 2.3% |
| 1 | Top-k under the mask-alone run's split against uniform | 0.8% |
| 1 | The fixed mask against the baseline | 1.4% |
| 2 | The joint arm below the baseline at 10,000 steps | 3.8% |
| 2 | Scale inside top-k at rate 0.003 above the baseline | 3.1% |
| 2 | The warm-started baseline above the run it started from | 1.8% |
| 2 | Scale inside top-k above the warm-started baseline | 4.0% |
| 2 | Between the cut-off thresholds' two rates | 3.0% |
| 2 | Between the joint arm's three threshold rates (0.1, 0.03, 0.01) | 1.1% to 4.4% (0.1 against 0.03 is at the line) |

So round 1's statements "C is half right" (the split gives 2.3% of 4.0%) and "the mask's lead is the same with
and without the bypass" are **unconfirmed**: both rest on differences inside the noise. What round 1 can still
say is that none of those five differences is large.

**Above the line, still single-seed and under-trained:**

- Round 1: the bypass is worth 8.0% at 5%; the joint arm leads by 15.2% at 1% and 27.8% at 30%; the mask alone is
  9.5% below the baseline at 30%; no neurons and random neurons are 4 to 5 times the baseline.
- Round 2: thresholds in the layer's cut-off, 13.0% and 10.4% below the baseline; one threshold a layer, 9.0%;
  the joint arm at threshold rates 0.03 and 0.01, 8.3% and 7.1%; scales inside top-k at rates 0.01 and 0.03, 9.6%
  and 16.4% above; under the joint run's split, 7.3% above its parent; 10,000 steps against 5,000, 7.8% lower;
  top-k under the joint run's split at 30%, 17.9% below.

#### B3. Batch size (baseline, the same 40,000 contexts read)

| Contexts an update | Updates | 3e-5 | 1e-4 | 3e-4 | Seconds |
|---|---|---|---|---|---|
| 8 | 5,000 | 0.4695 | **0.4345** | 0.4679 | 2,134 |
| 32 | 1,250 | 0.5408 | 0.4565 | 0.4489 | 2,036 to 2,191 |

**8 contexts an update is kept.** Its best is 3.3% below the larger batch's best at the same cost; that is inside
the noise, so the two levels are not told apart by KL, and nothing argues for changing. The larger batch's best
rate is the highest tried, so one further run at 1e-3 is in wave 2; if it came in more than 4.3% under 0.4345 the
level would be reconsidered. B2 had said a batch four times larger has four times the gradient agreement; it does
not buy a better run at the same tokens.

#### The thresholds' rate at 64 a layer (the mask alone)

0.989 at rate 0.1, 1.215 at rate 0.01: **0.1**, as at 1% and 5%.

#### B6. The bypass check at the new counts

| Neurons a layer | Baseline, validation KL at K | The correction with no neuron kept (1.56) is |
|---|---|---|
| 32 | 0.549 | 2.8 times higher |
| 64 | 0.4345 | 3.6 times higher |
| 128 | 0.336 | 4.6 times higher |
| 256 | 0.2555 | 6.1 times higher |

The gap is large at every count, so the bypass lead (the correction makes the kept neurons matter little) stays
closed at all four. The baseline's rate is tuned only at 64; the other three are references for the gap.

#### One thing wave 1 shows that it was not built to test

At 64 a layer the old joint arm is **12.7% below the baseline** (0.3793 against 0.4345, validation; 12.5% on test),
nine times the baseline's data-order noise, and ahead at matched tokens from the first fifth of training
(0.555 against 0.597 at 6,400 contexts; 0.451 against 0.518 at 21,600). Final slopes: -1.5% for the joint arm,
-2.9% for the baseline, so the baseline is closing. It is not a verdict (Amendment 1, C): B4's curves on fresh
text decide whether the lead holds as both arms approach convergence.

### Wave 2 (launched 28 Nov, 03:22 UTC): B4's learning curves, and B3's further run

19 runs on 12 machines (`configs/improve-b4/`): both arms at 64 a layer, the correction at 3e-5, 1e-4 and 3e-4, at
1, 2 and 4 times 40,000 contexts, every context read once from the extended token file (300,000 contexts; rows 0
to 43,000 are the old file, so validation and test text are unchanged); and the larger batch at 1e-3. Planned cost
$19. About $3 of it was lost before a run started: the wait for four slow machines blocked the launch for 20
minutes, and I then edited tracked files (wave 1's postmortems) while the launch was shipping, so eight machines
refused the commit and stood idle until I committed. Tracked files are not touched during a launch from here on.

### Wave 2 (28 Nov, 03:22 to 06:35 UTC): B4's learning curves, and B5's report

18 runs at 64 a layer, seed 42, 8 contexts an update, on the extended token file (every context read once), and
B3's further run. All 19 have a digest, a postmortem and an index line. Validation KL at exactly K (592 contexts);
in brackets the change of the probe KL over the run's last 20% of tokens (the amendment's stop rule asks for
under 1%).

| Arm | Rate | 40,000 contexts (10.2M tokens) | 80,000 (20.4M) | 160,000 (40.8M) |
|---|---|---|---|---|
| Top-k + correction | 3e-5 | 0.4680 (-0.9%) | 0.4159 (-2.2%) | 0.3608 (-1.2%) |
| Top-k + correction | 1e-4 | **0.4304** (-3.7%) | **0.3978** (-3.7%) | **0.3510** (-5.7%) |
| Top-k + correction | 3e-4 | 0.4811 (-8.3%) | 0.4409 (-8.8%) | 0.4139 (-6.7%) |
| Mask + correction | 3e-5 | 0.4163 (-3.3%) | 0.3583 (-4.2%) | 0.3146 (-3.0%) |
| Mask + correction | 1e-4 | **0.3807** (-4.9%) | **0.3394** (-6.3%) | **0.3125** (-5.0%) |
| Mask + correction | 3e-4 | 0.4275 (-8.5%) | 0.4090 (-8.0%) | 0.3867 (-10.5%) |

The mask + correction arm against the baseline:

| | 40,000 contexts | 80,000 | 160,000 |
|---|---|---|---|
| Each arm at its best rate (1e-4 for both, at every budget) | 11.6% lower | 14.7% lower | 11.0% lower |
| Both at 3e-5 | 11.0% lower | 13.8% lower | 12.8% lower |
| Both at 3e-4 | 11.1% lower | 7.2% lower | 6.6% lower |

#### B5. The curves on one axis

- **Where they separate.** Inside the 160,000-context runs the baseline is ahead for the first 1,600 contexts
  (0.720 against 0.748 at rate 1e-4, on the probe batch), the arms cross before 6,400 contexts, and the mask +
  correction arm is ahead from there to the end: by 3.6% at 6,400 contexts, 5% to 7% between 25,600 and 80,000,
  8.5% at 120,000 and 10.5% at 160,000 (rate 1e-4); at 3e-5 by 7% to 13% from 12,800 contexts on (11.5% at
  the end). They do not meet again.
- **Whether the 5,000-step ordering holds.** Yes. At each arm's best rate the lead is 11.6%, 14.7% and 11.0% at
  1, 2 and 4 times the tokens: every one above the 4.3% line for one seed, none at the 15% the pass rule asks for.
  The lead neither opens nor closes with length.
- **Final slopes.** No run at 1e-4 or 3e-4 has flattened. At 160,000 contexts the probe KL still falls over the
  last 20% of tokens by 5.7% (baseline) and 5.0% (mask + correction) at 1e-4, and by 1.2% and 3.0% at 3e-5. By the
  amendment's rule every one of them is **under-trained**, the baseline at 3e-5 least. Doubling the tokens lowers
  the baseline by 7.6% and then 11.8%, and the mask + correction arm by 10.8% and then 7.9%.
- **A plateau checked at a second rate.** There is no plateau to check: the lowest rate is the flattest at the
  end and is not the best. At 160,000 contexts 3e-5 is within 2.8% (baseline) and 0.7% (mask + correction) of
  1e-4, so the best rate is about to move down; at the longest run both rates are run again.
- **Fresh text.** At 40,000 contexts the fresh-text runs match the old-text ones (0.4304 against 0.4345 for the
  baseline, 0.3807 against 0.3793 for the joint arm: under 1%). Validation KL is below training KL in all 18 runs
  (by 0.2% to 3.6%): nothing is memorised when every context is read once. Round 2's second pass over the old
  text had validation 8% to 11% above training.
- **A run's intermediate value is not its value at that length.** When they had read 40,000 contexts the 1e-4
  baselines stood at 0.422 (the 40,000-context run, finished), 0.471 (the 80,000 one) and 0.500 (the 160,000 one):
  the schedule, not the tokens, sets the value inside a run. Curves over budgets are read from the ends of runs.

**B3 closed.** The larger batch at 1e-3 gives 0.5247, worse than at 3e-4 (0.4489) and than 8 contexts an update
(0.4345). 8 contexts an update stands.

**What B4 does not yet give:** a converged pair. The stop rule sends both arms to the longest run the fresh text
allows (297,000 contexts, 7.4 times the old budget, in place of 8 times), at 1e-4 and 3e-5. Those four runs were
launched at 06:44 UTC with 14 reference runs of the two existing arms (128 a layer at three rates, seeds 0 and 1
at 64, and 32 and 256 a layer); planned cost $19.

Cost of wave 2: $18.16 against $19 planned, of which about $3 was idle time before the runs started (see above).

### Wave 3, the reference runs (28 Nov, 06:44 to 09:20 UTC): the two existing arms at the other counts and seeds

No new method. 8 contexts an update, 40,000 fresh contexts (10.2M tokens), the correction at 1e-4 unless said,
thresholds at 0.1. Validation KL at exactly K, with test KL beside it; the change over the last 20% of tokens is
-3% to -6% in every run, so **all are under-trained** and nothing here is a verdict. One machine ran at 1.2 s a
step and would have passed its deadline; it was dropped and its second run (the baseline at 128 a layer and 3e-5)
was run again on another machine.

**64 a layer, three seeds** (seed and data order change together):

| | Seed 42 | Seed 0 | Seed 1 | Mean |
|---|---|---|---|---|
| Top-k + correction, validation | 0.4304 | 0.4337 | 0.4357 | 0.4333 |
| Mask + correction, validation | 0.3807 | 0.3809 | 0.3788 | 0.3801 |
| Difference, validation | -11.6% | -12.2% | -13.1% | **-12.3%** |
| Top-k + correction, test | 0.4282 | 0.4326 | 0.4323 | 0.4310 |
| Mask + correction, test | 0.3769 | 0.3793 | 0.3766 | 0.3776 |
| Difference, test | -12.0% | -12.3% | -12.9% | **-12.4%** |

The standard deviation over seeds is 0.6% of the mean for the baseline and 0.3% for the joint arm, under B1's
1.4%. By the pass rule the old joint arm is lower in every seed and 12.4% lower on average: above the noise line
for three-seed means (2.9%) by a wide margin, **under the 15% the rule asks for**. So at the main setting the arm
of 26 Nov, untouched, is a real improvement over the baseline that does not yet pass.

**The other counts, seed 42** (the baseline's rate is tuned only at 64 and, below, at 128):

| Neurons a layer | Top-k + correction | Mask + correction | Difference (validation) | Difference (test) |
|---|---|---|---|---|
| 32 | 0.5481 | 0.4677 | -14.7% | -13.6% |
| 64 (three-seed mean) | 0.4333 | 0.3801 | -12.3% | -12.4% |
| 128 | 0.3339 | 0.3001 | -10.1% | -9.6% |
| 256 | 0.2612 | 0.2502 | -4.2% | -4.3% |

The lead shrinks steadily as more neurons are kept: 14.7%, 12.3%, 10.1%, 4.2%. At 256 a layer it is at the noise
line for one seed. (The 30% reference cell of round 1, 922 a layer, has the lead back at 27.8%: between 256 and
922 a layer something else takes over, which round 2 traced mostly to the split of K across layers.)

**128 a layer, the three rates:** 1e-4 gives 0.3339 (baseline) and 0.3001 (joint); 3e-4 gives 0.4018 and 0.3710;
3e-5 gives 0.3383 and 0.3148 (the baseline's run at 3e-5 came in at 10:16 UTC from its second machine). 1e-4 is
the best rate for both arms, as at 64, and at their best rates the joint arm is 10.1% lower.

What this sets for the candidates: at 64 a layer a change must add about 3 points to the old joint arm's 12.4% to
pass, and at 128 about 5 points to its 10%; at 32 and 256 the old arm already meets "not worse on average".

### Wave 3, B4's last leg (28 Nov, 06:44 to 13:50 UTC): the whole fresh pool, and part B closed

Both arms at 64 a layer, seed 42, every context of the fresh pool read once: 297,000 contexts, 75.7M tokens, 7.4
times the old budget (the stop rule's "8 times" is not reachable on fresh text). Validation KL at exactly K; in
brackets the change of the probe KL over the last 20% of tokens.

| Arm | Rate | 40,000 contexts | 80,000 | 160,000 | 297,000 |
|---|---|---|---|---|---|
| Top-k + correction | 3e-5 | 0.4680 | 0.4159 | 0.3608 | 0.3271 (-3.1%) |
| Top-k + correction | 1e-4 | **0.4304** | **0.3978** | **0.3510** | **0.3214** (-5.7%) |
| Mask + correction | 3e-5 | 0.4163 | 0.3583 | 0.3146 | **0.2856** (-5.7%) |
| Mask + correction | 1e-4 | **0.3807** | **0.3394** | **0.3125** | 0.2888 (-6.3%) |
| Lead, each arm at its best rate | | 11.6% | 14.7% | 11.0% | **11.2%** |

Test KL at 297,000 contexts: 0.3185 and 0.3248 (baseline at 1e-4 and 3e-5), 0.2867 and 0.2842 (mask + correction):
10.8% lower, best against best.

**B5, final.**

- **The 5,000-step ordering holds to the longest run.** The lead is 11.6%, 14.7%, 11.0% and 11.2% at 1, 2, 4 and
  7.4 times the tokens, every one well above the 4.3% line and none at 15%. Inside the longest runs the arms cross
  before 6,400 contexts; after that the mask + correction arm is ahead at every point looked at but one (level at
  80,000 contexts at rate 1e-4, on the 8-context probe batch), and by 8% to 15% over the second half.
- **Neither arm converges within the fresh text.** At 297,000 contexts both still improve by 3% to 6% over the
  last 20% of tokens; from 160,000 to 297,000 contexts the baseline fell by 8.4% and the mask + correction arm by
  8.6%. By the amendment's rule every run of this loop is under-trained, and will be at any length this budget
  can pay for. What can be said instead is that the lead does not depend on the length: it is the same at four
  lengths over a factor of 7.4 in tokens.
- **The best rate has started to move down** for the mask + correction arm (3e-5 is 1.1% ahead of 1e-4 at the
  longest run, inside the noise) and not yet for the baseline (1e-4 ahead by 1.8%).
- **Nothing is memorised** on fresh text: validation is within 2.4% of training in all four runs.

**Part B is closed.** The set-up for everything that follows on Qwen3-0.6B: 8 contexts an update; the correction
at 1e-4 for both arms (the best of three at 64 and at 128 a layer); thresholds at 0.1 for the old arm; the
extended token file with every context read once; comparisons at exactly K on the 592 validation contexts, test
KL read after; one-seed differences under 4.3% and three-seed mean differences under 2.9% not interpreted.
Because no run converges, a verdict from here on is stated at a named number of tokens with both arms' slopes,
and flagged under-trained; the evidence that this is fair to both arms is the constant lead above.

Cost of wave 3: $9.40 for the four long runs and $9.34 for the reference runs (two slow hosts and a slow
machine), $18.74 against $19 planned.

## Round 3 (planned 28 Nov, 09:30 UTC; launched 13:57 UTC, when B4's longest runs were in)

The first round under Amendment 1's settings: 64 neurons a layer, seed 42, part B's set-up (8 contexts an update,
40,000 fresh contexts, the correction at 1e-4, thresholds' rate 0.1 for the old arm). The target at this seed:
baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). A candidate has to add about 3 points
to pass at 64. One seed, so a difference under 4.3% is not distinguishable; nothing from this round is a verdict
until it is repeated on three seeds at matched tokens with both arms' slopes stated.

### Competing explanations for what the old arm's lead at 64 a layer is made of

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| S | What the model class can express | The lead is the learned split of K across layers. Top-k's ranking inside each layer is already right; only "how many where" is learned. | The split alone, with the same count at every token (D2, 28 trained numbers), is within 4.3% of the old joint arm. | D2 is nearer the baseline than the joint arm. |
| V | The scoring's freedom | The lead needs the count to vary by token: easy tokens give neurons to hard ones, which a fixed count per token cannot do. | One threshold a layer (a split and a free count, magnitude ranking forced) matches the old joint arm, and D2 (the same split, fixed count) falls short of both. | D2 matches one threshold a layer. |
| N | Choice of neurons | The lead is which neurons are kept inside a layer, away from magnitude ranking. | Per-neuron forms (the old arm, the cut-off thresholds, D1) are more than 4.3% below one threshold a layer. | They are within 4.3% of it. |
| F | The start | The per-neuron thresholds start far from magnitude ranking and pay for it; started at the layer's cut-off they gain. | The cut-off thresholds are at least 4.3% below the old joint arm, as they were at 154 a layer (9 points). | Within 4.3% of the old arm: at 64 the start does not matter. |

### Experiment (`configs/improve-r3/`, 9 runs)

| Run | What changes, against what | Tests |
|---|---|---|
| `il06-joint-cut-thr0.005-fresh-b1`, `-thr0.002-` | The old joint arm with thresholds measured in the layer's cut-off, at two rates | F, N |
| `il06-joint-layerthr-fresh-b1` | The old joint arm with one threshold a layer | V, N |
| `il06-split-lr0.01-fresh-b1`, `-lr0.03-` | D2: the baseline with a learned split (one shift a layer, the multiplier, the same count at every token) | S, V |
| `il06-topk-rcorr-cont` | The finished baseline, 40,000 more contexts at a constant 1e-5 | the warm-start pair's baseline |
| `il06-split-cont-lr0.01` | D2 from the finished baseline, same continuation | S from a warm start |
| `il06-scaled-split-cont-lr0.001`, `-lr0.003` | D1 as the amendment words it: D2 plus a trained scale per neuron, from the finished baseline | N |

D1 and D2 are built as `topk_scaled` with `learn_split` (commit eb164f5): a layer keeps the top of its ranking
(magnitude times a scale per neuron); one trained shift a layer sets how many, the same number at every token of
a batch; the joint arm's multiplier holds the total; at inference the counts are whole numbers in proportion that
sum to K, so the count is exactly K at every token and no scale is solved. With every shift at 0 and scale at 1
it is the baseline.

The warm-started runs do not warm the rate up again (round 2 showed that throws the start away): the correction
continues at the first run's floor, constant, on contexts in another order, and the baseline is continued the
same way. They have read 80,000 contexts in all; they are compared with the continued baseline, and set beside
the 80,000-context runs of B4 (baseline 0.3978, joint 0.3394).

### Cost planned

9 runs of about 50 minutes on 5 machines: **$5**.

### Round 3, first results (28 Nov, 15:00 UTC; five runs still training)

| Run | Validation KL at K | Against the baseline (0.4304) | Against the old joint arm (0.3807) | Test KL |
|---|---|---|---|---|
| Cut-off thresholds, rate 0.005 | 0.3581 | **16.8% lower** | 5.9% lower | 0.3570 |
| Cut-off thresholds, rate 0.002 | 0.3755 | 12.8% lower | 1.4% lower (not distinguishable) | 0.3735 |

Both have postmortems. The rate-0.005 run is **kept**, at 40,000 contexts and subject to confirmation: both
differences are above the 4.3% line, it is ahead of the baseline at every point of the curve and of the old joint
arm over the second half, and its final slope (-5.3% over the last 20% of tokens) is not shallower than theirs
(-3.7%, -4.9%). The rate-0.002 run is discarded as a setting: its count falls 6.6% under K and the multiplier,
which only bounds the count from above, cannot bring it back.

## Round 4 (launched 28 Nov, 15:10 UTC, while round 3's other five runs train): confirming the cut-off thresholds

Not a new idea: the same change on more seeds and counts, so that the pass rule can be applied.
`configs/improve-r4/`, 11 runs, 40,000 fresh contexts each:

- 64 a layer: the cut-off thresholds on seeds 0 and 1; and at rate 0.01 on seed 42, the third value of the
  thresholds' rate (the baseline's rate had three values too).
- 128 a layer: the cut-off thresholds on three seeds, and the baseline's seeds 0 and 1.
- 32 and 256 a layer: the cut-off thresholds on seed 42.
- The old joint arm trained in half batches (two batches of 4 contexts an update, the penalty on each half):
  Qwen3-1.7B's set-up, checked on Qwen3-0.6B as the brief asks.

Planned cost: **$5.50**.

## Round 3: result (28 Nov, 16:00 UTC; all 9 runs, postmortems and index lines written)

64 neurons a layer, seed 42, part B's set-up. Validation KL at exactly K; test KL beside it. Every run is still
improving over its last 20% of tokens (by 2% to 5%), so each line is a comparison at the stated number of tokens,
flagged under-trained.

From the start, 40,000 contexts (baseline 0.4304, test 0.4282):

| Run | Validation | Against the baseline | Against the old joint arm | Test | Verdict |
|---|---|---|---|---|---|
| Old joint arm (reference) | 0.3807 | 11.6% lower | | 0.3769 | |
| Cut-off thresholds, rate 0.005 | **0.3581** | **16.8% lower** | 5.9% lower | 0.3570 | keep |
| Cut-off thresholds, rate 0.002 | 0.3755 | 12.8% lower | 1.4% lower (n.d.) | 0.3735 | discard |
| One threshold a layer | 0.3906 | 9.3% lower | 2.6% higher (n.d.) | 0.3873 | discard |
| D2: learned split, same count at every token, rate 0.01 | 0.4221 | 1.9% lower (n.d.) | 10.9% higher | 0.4177 | discard |
| D2, rate 0.03 | 0.4238 | 1.5% lower (n.d.) | 11.3% higher | 0.4201 | discard |

From the finished baseline, 40,000 more contexts at the floor rate (80,000 in all):

| Run | Validation | Against the continued baseline | Test | Verdict |
|---|---|---|---|---|
| Baseline continued | 0.3996 | | 0.3984 | baseline |
| D2 continued | 0.3859 | 3.4% lower (n.d.) | 0.3839 | discard |
| D1 (scale per neuron + split), rate 0.001 | 0.3762 | 5.9% lower | 0.3740 | discard |
| D1, rate 0.003 | 0.3764 | 5.8% lower | 0.3737 | discard |

("n.d.": not distinguishable, under the 4.3% line for one seed. For scale at 80,000 contexts on one schedule: the
baseline is at 0.3978 and the old joint arm at 0.3394.)

What each explanation's test showed:

- **S (the lead is the split of K across layers): refuted at 64 a layer.** D2 learns a strong split (19 to 179
  neurons a layer against 64) with a clear gradient and is within 2% of the baseline, from the start and from the
  finished baseline. Round 1's small numbers for copied splits at 154 a layer pointed the same way and were
  inside the noise.
- **V (the lead needs the count to vary by token): supported.** One threshold a layer keeps the largest
  magnitudes inside each layer and learns the same kind of split as D2, but its count varies from token to token
  (spread 344 around 1,792): it is 9.3% below the baseline, and 7.5% below D2. That difference is what a count
  free to vary by token is worth here.
- **N (the choice of neurons inside a layer): supported for the cut-off form.** The cut-off thresholds are 8.3%
  below one threshold a layer; the old joint arm is level with it (2.6%, n.d.). So per-neuron thresholds add
  something beyond a split and a free count only when they start at the layer's cut-off.
- **F (the start): supported.** The cut-off thresholds are 5.9% below the old joint arm at rate 0.005. At rate
  0.002 the gain is lost because the count falls 6.6% under K: the multiplier only bounds the count from above.
- **D1 as the amendment words it** (rank inside each layer by a trained scale, the multiplier kept, the split
  learned, from the trained baseline): it works and does no harm at rates 0.001 and 0.003, 5.9% below the
  continued baseline. With the same count at every token it stays about 10% behind the old joint arm.
- **The warm start, done without a second warm-up, is sound:** the continued baseline equals the one-schedule
  run at the same tokens (0.3996 against 0.3978).

**Something the lead author should see.** The baseline keeps exactly K neurons at every token. The mask arms keep
K per token **on average over tokens**: the scoring solves one scale so that the mean count is K, and the count
at a single token varies (standard deviation 350 to 450 around 1,792 at 64 a layer). Round 3 shows that this
freedom is where most of the lead comes from: the forms with the same count at every token (D2, D1) gain 2% to
6%, the forms with a varying count 9% to 17%. Rule 1 of the brief says "test KL at exactly K neurons per token".
Every mask number of this project, including the brief's own table, has been scored at K on average, so I keep
working under that reading; if "exactly K" is meant at every token, the candidates to carry forward are D1 and D2
and the method is not near done.

### Cross-run table, round 3 (final values)

| run | validation KL at K | against baseline | falling at the end | selection at 90% (step) | re-mixing at 90% (step) | selection moved | overlap with top-k | inside own-count top-k | overlap with reference mask | bypass share | kept-neuron share | re-mixing change | half-batch sign agreement | scale for exactly K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42 | 0.430 | - | -1.8% | - | 2300 | - | 1.00 | 1.00 | - | 0.0701 | 0.565 | 18.4 | - | 1.00 |
| il06-joint-fresh-b1-lr0.0001-K1792-s42 | 0.381 | -11.6% | -1.4% | 1900 | 2450 | 0.986 | 0.418 | 0.725 | - | 0.0617 | 0.582 | 15.8 | 0.499 | 0.997 |
| il06-joint-cut-thr0.002-fresh-b1-K1792-s42 | 0.375 | -12.8% | -2.7% | 650 | 2200 | 0.262 | 0.594 | 0.923 | - | 0.0671 | 0.579 | 17.6 | 0.502 | 0.960 |
| il06-joint-cut-thr0.005-fresh-b1-K1792-s42 | 0.358 | -16.8% | -3.4% | 850 | 2200 | 0.302 | 0.545 | 0.863 | - | 0.0644 | 0.584 | 17.0 | 0.500 | 0.995 |
| il06-joint-layerthr-fresh-b1-K1792-s42 | 0.391 | -9.3% | -2.7% | 460 | 2350 | 0.465 | 0.508 | 1.00 | - | 0.0645 | 0.586 | 17.3 | 0.643 | 1.00 |
| il06-scaled-split-cont-lr0.001-K1792-s42 | 0.376 | -5.9% | -1.8% | 4250 | - | 0.0794 | 0.564 | 0.902 | - | 0.0695 | 0.563 | 18.9 | 0.502 | 1.00 |
| il06-scaled-split-cont-lr0.003-K1792-s42 | 0.376 | -5.8% | -0.7% | 3850 | - | 0.172 | 0.533 | 0.830 | - | 0.0697 | 0.564 | 18.8 | 0.499 | 1.00 |
| il06-split-cont-lr0.01-K1792-s42 | 0.386 | -3.4% | +0.4% | 650 | - | 0.330 | 0.558 | 1.00 | - | 0.0697 | 0.560 | 18.9 | 0.786 | 1.00 |
| il06-split-lr0.01-fresh-b1-K1792-s42 | 0.422 | -1.9% | -1.7% | 1150 | 2350 | 0.398 | 0.510 | 1.00 | - | 0.0643 | 0.584 | 17.7 | 0.893 | 1.00 |
| il06-split-lr0.03-fresh-b1-K1792-s42 | 0.424 | -1.5% | -2.2% | 430 | 2350 | 0.399 | 0.510 | 1.00 | - | 0.0645 | 0.582 | 17.7 | 0.679 | 1.00 |
| il06-topk-rcorr-cont-K1792-s42 | 0.400 | - | -0.4% | - | - | - | 1.00 | 1.00 | - | 0.0733 | 0.549 | 19.2 | - | 1.00 |

### Decision

- **Kept:** thresholds measured in the layer's cut-off, rate 0.005, with the multiplier. Round 4 (launched 15:06
  UTC) applies the pass rule to it: three seeds at 64 and at 128 a layer, 32 and 256, and the rate 0.01.
- **Discarded:** D2; D1 as the route to done; one threshold a layer; the rate 0.002.
- **Follow-up from this round:** the count's control (a two-sided term, so a slow threshold rate cannot leave the
  count under K) is the next single change to test on the kept form, if round 4 leaves a gap to close.

### Untested assumptions after round 3

- That K on average over tokens is an acceptable reading of "exactly K neurons per token" (see above).
- That the cut-off form's gain holds on seeds 0 and 1, at 128 a layer, and on Qwen3-1.7B.
- That 40,000 contexts is representative for the cut-off form as it was for the old arm (B5 covered the old arm
  only; the kept form needs its own point at a longer length).
- That the correction's rate 1e-4, tuned for the baseline and the old arm, is also right for the cut-off form.

### Cost

Round 3: $3.71 against $5 planned.

## Round 4: result (28 Nov, 17:05 UTC; all 11 runs, postmortems and index lines written)

The kept form (thresholds measured in the layer's cut-off, rate 0.005, the multiplier, the correction at 1e-4) on
Qwen3-0.6B at 40,000 fresh contexts. Every run still improves by 3% to 7% over its last 20% of tokens, the
baselines too: these are comparisons at 40,000 contexts, flagged under-trained.

**The pass rule, on test KL at exactly K** (lower in every seed, and 15% lower on average):

| Neurons a layer | | Seed 42 | Seed 0 | Seed 1 | Mean | Rule |
|---|---|---|---|---|---|---|
| 64 | Top-k + correction | 0.4282 | 0.4326 | 0.4323 | 0.4310 | |
| 64 | Cut-off thresholds + correction | 0.3570 | 0.3667 | 0.3616 | 0.3618 | |
| 64 | Difference | -16.6% | -15.2% | -16.3% | **-16.1%** | **beats** |
| 128 | Top-k + correction | 0.3303 | 0.3359 | 0.3287 | 0.3317 | |
| 128 | Cut-off thresholds + correction | 0.2872 | 0.2880 | 0.2906 | 0.2886 | |
| 128 | Difference | -13.1% | -14.3% | -11.6% | **-13.0%** | neither (lower in every seed, short of 15%) |

On validation the differences are 16.2% at 64 (16.8%, 15.3%, 16.4%) and 13.2% at 128 (13.2%, 14.4%, 11.9%).

**The other counts, seed 42 (test):** 32 a layer: 0.4586 against the baseline's 0.5413, 15.3% lower (old joint
arm 13.6%). 256 a layer: 0.2252 against 0.2565, 12.2% lower (old joint arm 4.3%). "Not worse on average" is met
on the one seed run at each.

**The thresholds' rate at 64 a layer:** 0.3679 at rate 0.01 against 0.3581 at 0.005 (validation): 0.005 is the
best of 0.002, 0.005 and 0.01.

**The half-batch check:** the old joint arm trained with two batches of 4 contexts an update, the count's penalty
on each half, is at 0.3832 against 0.3807 with one batch of 8 (test 0.3807 against 0.3769): 0.7% and 1.0%, inside
the noise. Qwen3-1.7B's set-up carries no handicap from its half batches.

**Where the kept form stands on Qwen3-0.6B:** it beats the fairly tuned baseline at 64 a layer by the pass rule
and is 13.0% below it at 128, lower in every seed; done needs 15% at 128 as well, on both models. One thing the
postmortems at 128 show: the count ends training 1.2% to 2.0% under K with the multiplier at or near zero in all
three seeds, because the multiplier only bounds the count from above; the scoring makes the count up with a scale
(0.992) the run was not trained at.

Cost: $4.92 against $5.50 planned.

## Round 5 (launched 28 Nov, 17:15 UTC): single changes to the kept form, aimed at 128 a layer

The kept form is 2.1% short of the pass line at 128 a layer (0.2898 on validation at seed 42; the line is 0.2838).
Its own noise between data orders is about 0.3% (B1's joint arm), so its variants can be compared at seed 42 to
about 1%. Everything is chosen on validation; whatever is chosen is then run on three seeds and the pass rule
applied on test.

### Competing explanations for the shortfall at 128

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| P | The count's control | The run ends 1% to 2% under K and is scored at K by a scale it never trained at. | Held at K from both sides, the kept form gains 0.5% to 1.5% and its scale for exactly K is 1. | No gain with the count at K. |
| T | Optimisation of the thresholds | The thresholds' rate (0.005, tuned at 64) or their gradient's noise is wrong for 128. | A slower rate with the count held (0.002), or a wider kernel (0.5), is 1% or more better. | 0.005 and width 0.2 stay best. |
| R | The correction's rate | 1e-4 was tuned for the baseline and the old arm, not for this form. | 3e-5 or 3e-4 is better than 1e-4 for the kept form. | 1e-4 stays best. |
| L | Training length | At 40,000 contexts the kept form's lead is not what it is later. | At 160,000 contexts (64 a layer) its lead over the baseline differs from 16.8% by more than 4.3%. | Within 4.3%: the lead is as stable as the old arm's. |

### Experiment (`configs/improve-r5/`, 11 runs, seed 42)

At 128 a layer, each one change from the kept form: the two-sided count (P); the two-sided count at rate 0.002
(T, one change from the previous); the rates 0.01 and 0.0025 (T: the three-value grid at 128); kernel widths 0.5
and 0.1 (T); the correction at 3e-5 and 3e-4 (R: the kept form's own three-value grid). At 64 a layer: the
two-sided count at both rates (no harm where it already passes); the kept form at 160,000 contexts (L).

### Cost planned

10 runs of 50 minutes and one of 2.7 hours on 6 machines: **$6.50**.

## Qwen3-1.7B: its set-up, started early (28 Nov, 17:20 UTC)

The kept form passes at 64 a layer on Qwen3-0.6B and not yet at 128, so the method has not moved to the second
model. Its set-up checks, which the skill asks for again whenever the model changes and which involve no new
method, are run now so they are not waited for later: a 100-step full-size check of the baseline and the kept
form with the probe (`configs/improve-check17/`; the probe batch is 4 contexts there, because 2 contexts are all
that fit with gradients), then the baseline's three rates at 64 and at 128 a layer and its data-order pair at 64
(`configs/improve-b17/`, 7 runs of about 75 minutes). Round 4 already showed that this model's half batches carry
no handicap. Planned cost: **$0.30** for the check and **$5** for the seven runs.

## Qwen3-1.7B: the full-size check (28 Nov, 17:11 to 17:40 UTC)

Passed: the baseline and the kept form trained 100 updates with the probe (a batch of 4 contexts there), wrote
every file, and their digests built. An update of two half-batches takes 0.91 s; a light point of the probe 1 s
and a deep point 14.5 s, so a 5,000-update run spends about 7% of its time in the probe. Cost $0.28. The seven
baseline set-up runs were launched at 17:47 UTC (planned $6.50, one run a machine).

## Round 5: result (28 Nov, 19:15 UTC; 10 of 11 runs; the 160,000-context run is still training)

Seed 42, 40,000 fresh contexts, each run one change from the kept form. Validation KL at exactly K, test beside
it. At 128 a layer the kept form is at 0.2898 (test 0.2872), the baseline at 0.3339 (0.3303), the pass line at
0.2838.

| Change (128 a layer) | Validation | Against the kept form | Against the baseline | Test | Against the kept form (test) | Verdict |
|---|---|---|---|---|---|---|
| Kernel width 0.5 (from 0.2) | **0.2837** | **-2.1%** | -15.0% | 0.2823 | -1.7% | keep |
| Kernel width 0.1 | 0.2907 | +0.3% | -12.9% | 0.2870 | -0.1% | discard |
| The correction at 3e-5 (from 1e-4) | 0.2858 | -1.4% | -14.4% | 0.2864 | -0.3% | inconclusive |
| The correction at 3e-4 | 0.3688 | +27.3% | +10.5% | 0.3639 | +26.7% | discard |
| Thresholds' rate 0.01 (from 0.005) | 0.2878 | -0.7% | -13.8% | 0.2850 | -0.8% | inconclusive |
| Thresholds' rate 0.0025 | 0.2903 | +0.2% | -13.1% | 0.2858 | -0.5% | discard |
| Count held from both sides | 0.2879 | -0.6% | -13.8% | 0.2869 | -0.1% | discard |
| Count held from both sides, rate 0.002 | 0.2981 | +2.9% | -10.7% | 0.2948 | +2.6% | discard |

At 64 a layer (kept form 0.3581): the count held from both sides gives 0.3732 (+4.2%) at rate 0.005 and 0.3776
(+5.4%) at 0.002. Discarded.

What each explanation's test showed:

- **T (the thresholds' gradient is noise-limited): supported, through the kernel's width.** Wider is better at
  each step: 0.2907, 0.2898, 0.2837 at widths 0.1, 0.2, 0.5. The thresholds' rate is flat between 0.0025 and
  0.01 at 128.
- **P (the count's control): not supported as built.** A signed multiplier with the old gains does not hold the
  count at K: it ends 5% under K at 128 (rate 0.005), 9% under at rate 0.002, and 15% over at 64 (rate 0.002).
  Where it does end near K (64 a layer, rate 0.005) the run is 4.2% worse. The one-sided control stays.
- **R (the correction's rate for this form): not a lever.** 3e-5 is 1.4% better on validation and 0.3% on test:
  that disagreement is the resolution of one seed. 3e-4 is far worse, as for the other two arms.
- **L (length): pending** (the kept form at 160,000 contexts ends about 20:15 UTC).

### Decision

- **Kept:** the kernel's width 0.5. The kept form is now: thresholds in the layer's cut-off, all from 1, rate
  0.005, kernel width 0.5, the one-sided multiplier, the correction at 1e-4.
- Round 6 confirms it where the pass rule needs it and tests one step further (width 1.0).

Cost so far: the ten short runs' machines, about $4.60; one machine still running.

## Round 6 (launched 28 Nov, 19:10 UTC): the wider kernel on more seeds and counts

`configs/improve-r6/`, 11 runs, 40,000 fresh contexts:

- 128 a layer: width 1.0 (seed 42); width 0.5 with the correction at 3e-5, and with the thresholds at 0.01 (the
  two changes round 5 left inconclusive; each one change from the new kept form); width 0.5 on seeds 0 and 1.
- 64 a layer: width 0.5 on three seeds (one setting for every count; the old width passes there).
- 32 and 256 a layer: width 0.5 on seed 42.
- 64 a layer: the thresholds left untrained at the layer's cut-off under a trained correction: the remove-one
  ablation of the thresholds' training, which the final report needs.

Planned cost: **$5.50**.

## Qwen3-1.7B: the baseline's set-up, first seven runs (28 Nov, 17:47 to 19:22 UTC)

`configs/improve-b17/`, top-k with the trained correction, 20,000 fresh contexts (5.1M tokens), 5,000 updates of
two half-batches of 2 contexts, seed 42. Validation KL at exactly K (test beside it); postmortems and index lines
written. Cost **$4.58** (planned $5).

| Correction's rate | 64 a layer: validation (test) | 128 a layer: validation (test) | Spike windows (64, 128) |
|---|---|---|---|
| 3e-5 | 0.5689 (0.5698) | **0.4049** (0.4063) | 0, 0 |
| 1e-4 | **0.5480** (0.5475) | 0.4363 (0.4371) | 13, 23 |
| 3e-4 | 0.6673 (0.6590) | 0.5933 (0.5891) | 23, 15 |
| 1e-4, data order 0 | 0.5739 (0.5748) | not run | 25 |

- **The data order alone moves the run at 1e-4 by 4.7%** (0.5480 and 0.5739), against 1.4% on Qwen3-0.6B. The
  prediction (within 3%) is refuted. The runs at 1e-4 and 3e-4 have spikes in 13 to 25 of 139 windows; the runs at
  3e-5 have none on the same batches, so the spikes come from the rate with 4 contexts an update (inferred).
- **At 128 a layer 3e-5 is the best rate, at the edge of the grid** (7.2% below 1e-4): the prediction "1e-4 is
  best" is refuted there and, as that prediction said, the grid goes down by one value.
- **At 64 a layer 1e-4 is 3.7% below 3e-5, inside the data-order noise:** not distinguishable from one run each.
- Every run is under-trained (validation still falling by 2.9% to 11.8% over the last 20% of tokens) and none
  memorises (validation 3.4% to 7.9% below training).

**Extension (4 runs, planned $3, launched now):** 1e-5 at 64 and at 128; the second data order at 3e-5 at 64 and
at 128. Rule fixed before they run: the baseline's rate at each count is the one with the lowest validation KL at
exactly K, averaged over the data orders run at that rate. Nothing in the baseline draws random numbers, so a
run with data order 0 is also its seed 0. The noise line for this model is set from the pair at the chosen rate.
No method run on this model before the method passes at 128 on Qwen3-0.6B (round 6).

## Round 7, first part (launched 28 Nov, 19:35 UTC): the baseline's seeds 0 and 1 at 32 and 256 a layer

"Not worse on average at 32 and 256" needs three seeds of both arms there; the baseline has seed 42 only (0.5481
and 0.2612 on validation). Its seeds 0 and 1 do not depend on which form of the method is kept, so they run now
(`configs/improve-r7/`, 4 runs, 40,000 fresh contexts, label `ilr7`). The method's seeds follow when round 6 has
fixed its form. Planned cost: **$2**.

## Amendment 2 received (28 Nov, 19:36 UTC)

Appended to the brief. What changes from here: the kept form is the method and is frozen after round 6 (the
kernel's width chosen on validation there); "K per token" is K on average over tokens for mask arms, accepted,
and every table says so; a second baseline is required, the untrained per-layer cut-off calibrated to K on
average with the trained correction on the three-rate grid (round 6's untrained-threshold run at 64 a layer is
its seed 42 at 1e-4); every result is reported against both baselines, with the best exact-count form beside
them; Qwen3-1.7B starts now with the frozen form; one reference without the correction; then the remove-one
ablation and a 160,000-context run at 128 on both models. No further single-change rounds on Qwen3-0.6B unless
worth more than 3% on validation. Round 7's first part (top-k's seeds 0 and 1 at 32 and 256) was launched at
19:35 UTC, a minute before the amendment arrived; Amendment 2 asks for seed 42 only at those counts, so those
four runs ($2) are more than it needs, and they are kept for Amendment 1's "not worse on average".

## Amendment 2, B: the cut-off baseline (launched 28 Nov, 19:38 UTC)

The variable-count baseline: an untrained magnitude cut-off per layer, calibrated so the layer keeps K / layers
neurons a token on average, with the trained correction. In the code it is the kept form with its thresholds
left at 1 and no multiplier (`improve.cutoff_baseline`); round 6's untrained-threshold run is this arm at 64 a
layer, 1e-4, seed 42. Scored like every mask arm: K on average over tokens.

- **Qwen3-0.6B** (`configs/improve-cutoff/`, 11 runs, label `ilcb06`, six machines): the three rates at 64 and
  128 a layer on seed 42; seeds 0 and 1 at 64 and 128 at 1e-4 (run now to save a round; if the grid picks
  another rate for this arm they are run again at it); 32 and 256 on seed 42. Planned cost **$5**.
- **Qwen3-1.7B** (`configs/improve-cutoff17/`, 8 runs, label `ilcb17`, eight machines): the four rates top-k was
  given (1e-5 to 3e-4) at 64 and 128 a layer on seed 42. Planned cost **$6**.

Neither depends on round 6. Credit before the launch: $204.78 (floor $75.72).

Launched: Qwen3-0.6B at 19:42 UTC on six machines; Qwen3-1.7B at 19:52 UTC on eight (the market under $0.60 an
hour gave one machine, so seven were rented at $0.45 to $0.68; the first waited ten minutes for the others).

## Round 5, explanation L: the kept form at 160,000 contexts (28 Nov, 20:00 UTC)

64 a layer, seed 42, kernel width 0.2 (round 4's form). Validation 0.2944 against top-k with the correction's
0.3510 at the same tokens: -16.1% (at 40,000 contexts: -16.8%). Test 0.2929 against 0.3491:
-16.1%. Both still improving. **The lead does not shrink with four times the text**, so it is not
a faster start. Cost $1.32; round 5 in all $6.14.

Round 6, 20:16 UTC: machine 63064007 lost its network before training (both its runs failed to download the
model); dropped ($0.52). Its two runs (width 0.5 at 64 a layer on seed 42; width 1.0 at 128) were launched again
at 20:22 UTC on two machines (label `ilr6b`, planned $1). First failure of each.

## Round 7, first part: result (28 Nov, 20:36 UTC)

Top-k with the correction on seeds 0 and 1 at 32 and 256 a layer (seed 42: 0.5481 and 0.2612 on validation,
0.5413 and 0.2565 on test). All within 3% of seed 42; all under-trained. Cost $1.88.

| Neurons a layer | Seed | Validation KL | Test KL |
|---|---|---|---|
| 32 | 0 | 0.5489 | 0.5468 |
| 32 | 1 | 0.5523 | 0.5483 |
| 256 | 0 | 0.2544 | 0.2515 |
| 256 | 1 | 0.2556 | 0.2537 |

## Qwen3-1.7B: top-k's set-up, the extension (28 Nov, 19:30 to 21:00 UTC)

Validation KL at exactly K (test beside it), seed 42, 20,000 fresh contexts. Cost $2.83.

| Run | 64 a layer | 128 a layer |
|---|---|---|
| 1e-5 | 0.6523 (0.6469) | 0.4507 (0.4516) |
| 3e-5, data order 0 | 0.5630 (0.5665) | 0.4209 (0.4168) |

- **Top-k's rate on this model, by the rule fixed before these runs** (lowest validation KL averaged over the
  data orders run): **1e-4 at 64 a layer** (mean of two orders 0.5610; 3e-5: 0.5660; 1e-5: 0.6523) and **3e-5 at
  128 a layer** (mean of two orders 0.4129; 1e-4: 0.4363; 1e-5: 0.4507). The grid is bracketed at both counts. At
  64 the two best rates are 0.9% apart, which is not distinguishable.
- **Noise from the data order:** 4.7% at 64 (1e-4), 1.0% at 64 (3e-5), 4.0% at 128 (3e-5). The single-run line
  on this model is taken as 4.7%: a one-seed difference under 14% between arms is "not distinguishable", so on
  Qwen3-1.7B only three-seed results are read.
- Top-k's seeds: order 0 is its seed 0 at both counts. Seed 1 at both counts, and seed 42 at 32 (at 1e-4) and at
  256 (at 3e-5; each count takes its neighbour's rate, for every arm), are launched now: 4 runs, planned **$3**.

## The cut-off baseline as first built drifts from K (28 Nov, 21:30 UTC)

Read from the first 17 runs' scoring (validation only so far; their postmortems follow with the tracked version's).
An untrained cut-off does not stay at K while the correction trains: the activations of later layers change, and
at the end the mask keeps far more than K. The scale that scoring needs to bring it back to K on average is 1.14
to 1.54 on Qwen3-0.6B and 1.33 to 1.81 on Qwen3-1.7B (on the probe batch the 1.7B run at 64 a layer, 3e-5, keeps
3,510 neurons a token against K = 1,792). The kept form's multiplier holds it within 0.5% (scale 0.996 to 1.004).
So these runs are scored far from the count their correction trained at, and their numbers at K (64 a layer on
Qwen3-0.6B: 0.4045 on validation; on Qwen3-1.7B 0.5792 at best, above top-k's 0.5480) understate a cut-off rule.

A baseline that is handicapped this way would flatter the method, so the cut-off baseline is run again **kept
calibrated**: at every training step each layer's cut-off moves 5% of the way to the cut-off that keeps K / layers
neurons a token on that batch (`mask.track_cut: 0.05`, new, unit-tested). Nothing about the selection is trained
and the count is free to vary by token. Both versions are reported; the tracked one is the baseline the method is
judged against. Same runs as before: Qwen3-0.6B 12 (`configs/improve-cutoff/*track*`, label `ilct06`), planned
**$5**; Qwen3-1.7B 8 (`configs/improve-cutoff17/*track*`, label `ilct17`), planned **$7**. Launched 21:30 UTC;
credit $182.75.

## Round 6: result, and the form frozen (28 Nov, 21:50 UTC; 11 runs, postmortems and index lines written)

Qwen3-0.6B, 40,000 fresh contexts. Mask arms keep K neurons a token **on average over tokens**; top-k keeps the
same count at every token. Validation KL (test beside it). Cost $4.79 (one machine lost its network; its two runs
were run again).

| Neurons a layer | Seed | Top-k with the correction | Kept form, width 0.2 | Kept form, width 0.5 |
|---|---|---|---|---|
| 32 | 42 | 0.5481 (0.5413) | 0.4619 (0.4586) | 0.4585 (0.4544) |
| 64 | 42 | 0.4304 (0.4282) | 0.3581 (0.3570) | 0.3605 (0.3573) |
| 64 | 0 | 0.4337 (0.4326) | 0.3673 (0.3667) | 0.3750 (0.3737) |
| 64 | 1 | 0.4357 (0.4323) | 0.3644 (0.3616) | 0.3628 (0.3587) |
| 128 | 42 | 0.3339 (0.3303) | 0.2898 (0.2872) | 0.2837 (0.2823) |
| 128 | 0 | 0.3379 (0.3359) | 0.2893 (0.2880) | 0.2910 (0.2899) |
| 128 | 1 | 0.3302 (0.3287) | 0.2909 (0.2906) | 0.2869 (0.2846) |
| 256 | 42 | 0.2612 (0.2565) | 0.2260 (0.2252) | 0.2271 (0.2236) |

- **The kernel's width is not a lever.** On validation, width 0.5 against 0.2: -0.7% at 32, +0.8% at 64 (three
  seeds), -1.0% at 128 (three seeds), +0.5% at 256. Round 5's 2.1% at 128 on seed 42 does not hold on the other
  seeds. Width 1.0 at 128: 0.2843, +0.2% against 0.5. Mean over the four counts: 0.5 is 0.1% lower, which is not
  distinguishable. **Frozen at 0.5** (lowest on validation by that margin; 0.2 is equivalent and is reported).
- Width 0.5 with the correction at 3e-5: 0.2839 (+0.1%); with the thresholds at 0.01: 0.2877 (+1.4%). Neither is
  worth 3%; discarded (Amendment 2, C).
- **Pass rule on test against top-k with the correction, width 0.5, three seeds:** 64 a layer: -16.6%, -13.6%,
  -17.0%; means 0.3632 against 0.4310, **-15.7%: beats.** 128 a layer: -14.5%, -13.7%, -13.4%; means 0.2856
  against 0.3316, **-13.9%: neither**, reported as it is. (Width 0.2: -16.1% and -13.0%.) Seed 42: 32 a layer
  -16.1%, 256 a layer -12.8%. Every arm is still improving at the end (under-trained).
- The thresholds left untrained at 64 a layer (the cut-off baseline as first built): 0.4045 (0.4039), 6.0% below
  top-k; its count drifted to 1.35 times K (previous section), so it is not yet the ablation.

**The frozen form:** per-neuron thresholds in the layer's cut-off, all from 1, rate 0.005, kernel width 0.5,
one-sided multiplier, the correction at 1e-4. No further single-change rounds on Qwen3-0.6B.

Launched next: Amendment 2, E (`configs/improve-e/`, 6 runs, label `ile`: the frozen form without the correction,
the earlier mask alone, top-k alone, at 64 and 128, seed 42), planned **$2.50**; and D's first step
(`configs/improve-d17/`, 8 runs, label `ild17`: the frozen form on Qwen3-1.7B on the four rates of the correction
at 64 and 128, seed 42), planned **$7**.

## The tracked cut-off baseline: first launch failed, launched again (28 Nov, 22:05 UTC)

Every run of the first launch (21:39 UTC) stopped at its first backward pass: the tracking wrote into the tensor
of cut-offs in place while an earlier layer's gradient still referred to it. My unit test moved the cut-off but
never differentiated, and I launched 14 machines without a check on one. Fixed (the pass reads a copy), the test
now differentiates, and 30 training steps with a correction on the test model hold the count at K. The 14
machines were destroyed after half an hour: **$3.25 lost.** Launched again from the fixed commit (same 20 runs,
labels `ilct06` and `ilct17`, planned $5 and $7). This counts as each run's first failure.

The cut-off baseline as first built: 19 postmortems and index lines written (verdict "reference"; its count ends
at 1.2 to 2.0 times K on Qwen3-0.6B and 1.6 to 2.6 times K on Qwen3-1.7B). At K on average it is 6% to 8% below
top-k with the correction on Qwen3-0.6B at 1e-4 (test, 64 and 128 a layer, three seeds) and above top-k at 64 a
layer on Qwen3-1.7B.

## Qwen3-1.7B: top-k with the correction, complete (28 Nov, 22:40 UTC)

At its chosen rates (1e-4 at 32 and 64, 3e-5 at 128 and 256). Earlier: 64 a layer seeds 42 and 0 test
0.5475 and 0.5748; 128 a layer 0.4063 and 0.4168. Cost $2.50.

| Neurons a layer | Seed | Validation KL | Test KL |
|---|---|---|---|
| 64 | 1 | 0.5688 | 0.5672 |
| 128 | 1 | 0.4026 | 0.4047 |
| 32 | 42 | 0.7120 | 0.7084 |
| 256 | 42 | 0.2952 | 0.2958 |

22:40 UTC: one machine of E's set failed its set-up at 21:57; the collector rented a replacement at once, but
the ship was refused because I had uncommitted edits open (the tracking fix), the mistake of round 2 again. The
replacement sat idle for 42 minutes ($0.32) until I launched its queue by hand; a spare I rented before seeing
this was destroyed ($0.02). E's two delayed runs end about 23:45.

## Qwen3-1.7B: the frozen form on the four rates, validation only (28 Nov, 23:50 UTC)

Seed 42, K on average over tokens. 64 a layer: 0.5295, 0.4727, 0.4993, 0.6243 at 1e-5, 3e-5, 1e-4, 3e-4 (top-k
at its best rate: 0.5480). 128 a layer: 0.3829, 0.3487, 0.4135, 0.5674 (top-k: 0.4049). Best rate 3e-5 at both
counts; the count ends within 0.3% of K there. At the method's own rate of 1e-4 it is 8.9% below top-k at 64 and
2.1% above at 128 (one seed; the data-order noise is 4.7%). Launched: the frozen form at 3e-5 on seeds 0 and 1
at 64 and 128 and seed 42 at 32 and 256 (6 runs, label `ild17s`), planned **$4.50**. Postmortems of the eight
grid runs follow.

## Amendment 2, E: the reference without the correction; and the 1.7B grid's test numbers (29 Nov, 00:10 UTC)

Qwen3-0.6B, seed 42, 40,000 fresh contexts, test KL (validation in the postmortems), K on average over tokens for
the two masks. Cost $2.12 (+$0.33 idle).

| Neurons a layer | Top-k alone (nothing trained) | Earlier mask alone | Frozen form without the correction | Frozen form | Top-k with the correction |
|---|---|---|---|---|---|
| 64 | 2.6327 | 0.9881 | 0.9546 | 0.3573 | 0.4282 |
| 128 | 1.4917 | 0.6769 | 0.6404 | 0.2823 | 0.3303 |

Without the correction the frozen form's selection is 64% and 57% below top-k alone and 3.4% and 5.4% below the
earlier mask. With the correction the lead over top-k is 16.6% and 14.5% on this seed: the correction closes
most of the distance between any two selections.

Qwen3-1.7B, the frozen form's grid on test (seed 42; against top-k with the correction at its chosen rate):
64 a layer: -3.6%, **-13.7%**, -10.2%, +13.0% at 1e-5, 3e-5, 1e-4, 3e-4; 128 a layer: -6.8%, **-13.9%**, +0.8%,
+37.5%. Read only with three seeds. 14 postmortems and index lines written. Grid cost $6.52.

## Qwen3-1.7B: the tracked cut-off baseline's grid, validation only (29 Nov, 01:30 UTC)

Seed 42, K on average. 64 a layer: 0.5978, 0.5229, 0.5205, 0.6385 at 1e-5, 3e-5, 1e-4, 3e-4 (top-k 0.5480, the
frozen form 0.4727). 128 a layer: 0.4061, 0.3684, 0.4175, 0.5892 (top-k 0.4049, the frozen form 0.3487). The
tracking holds the count: scale at scoring 1.001 to 1.005. Rates: 1e-4 at 64 (3e-5 is 0.5% behind, not
distinguishable), 3e-5 at 128. Tracking makes an update slower (1.3 s against 0.9 s; on Qwen3-0.6B 1.1 s against
0.4 s), so these runs cost more: grid cost $8.98. Launched: its seeds 0 and 1 at 64 and 128, and 32 and 256 on
seed 42 (6 runs, label `ilct17s`), planned **$6.50**.

## Amendment 2, F: the long runs and the ablation on Qwen3-1.7B (launched 29 Nov, 01:37 UTC)

`configs/improve-f/`, seed 42.

- **160,000 contexts at 128 a layer.** Qwen3-0.6B: the frozen form, top-k with the correction, and the tracked
  cut-off, all at 1e-4 (label `ilf06`). Qwen3-1.7B: the frozen form and top-k with the correction, both at 3e-5
  (label `ilf17`; about 10 hours each; the tracked cut-off is left out there, it would take about 14 hours).
  A verdict needs matched tokens, hence the baselines beside the one run Amendment 2 asks for.
- **Remove-one on Qwen3-1.7B** at 64 and 128 a layer (label `ilab17`): the old joint arm (the cut-off units
  removed) and the frozen form without the correction. The thresholds' training removed is the tracked cut-off
  baseline. On Qwen3-0.6B the three exist already (old joint arm, E, cut-off baseline).
- The tracking now finds the batch's cut-off with `topk` in place of `kthvalue` (the same number; an update
  with tracking took three times as long on Qwen3-0.6B).

Planned cost: **$6** on Qwen3-0.6B, **$9.50** for the two long runs on Qwen3-1.7B, **$2.50** for the ablation.

## The tracked cut-off baseline: Qwen3-0.6B complete, Qwen3-1.7B grid (29 Nov, 01:42 UTC)

20 postmortems and index lines written. The tracking holds the count (scale at scoring 1.000 to 1.005). Cost:
$9.05 on Qwen3-0.6B, $8.98 for the 1.7B grid. Test KL, K on average over tokens for both mask arms.

**Qwen3-0.6B (40,000 contexts; every arm at 1e-4)**

| Neurons a layer | Seed | Top-k with the correction | Tracked cut-off | Frozen form | Form against top-k | Form against the cut-off |
|---|---|---|---|---|---|---|
| 32 | 42 | 0.5413 | 0.5119 | 0.4544 | -16.1% | -11.2% |
| 64 | 42 | 0.4282 | 0.3964 | 0.3573 | -16.6% | -9.9% |
| 64 | 0 | 0.4326 | 0.4071 | 0.3737 | -13.6% | -8.2% |
| 64 | 1 | 0.4323 | 0.4001 | 0.3587 | -17.0% | -10.4% |
| 128 | 42 | 0.3303 | 0.3058 | 0.2823 | -14.5% | -7.7% |
| 128 | 0 | 0.3359 | 0.3062 | 0.2899 | -13.7% | -5.3% |
| 128 | 1 | 0.3287 | 0.3058 | 0.2846 | -13.4% | -6.9% |
| 256 | 42 | 0.2565 | 0.2355 | 0.2236 | -12.8% | -5.1% |

- **Against the cut-off baseline the frozen form is lower in every seed, by 9.5% on average at 64 a layer
  (0.3632 against 0.4012) and 6.6% at 128 (0.2856 against 0.3059): it does not beat it under the pass rule.**
  The cut-off baseline itself is 6.9% (64) and 7.8% (128) below top-k. So of the frozen form's lead over top-k,
  a little under half comes from a count that varies by token with no learned selection, and the rest from
  the trained thresholds.
- The cut-off's grid on seed 42 (validation): 64 a layer 0.4288, 0.3982, 0.4595 at 3e-5, 1e-4, 3e-4; 128 a
  layer 0.3054, 0.3069, 0.3856. Its rate is 1e-4 at 64 and, by 0.5%, 3e-5 at 128; as said before the runs, its
  seeds 0 and 1 at 128 are run again at 3e-5 (2 runs, label `ilct06b`, planned **$1.60**); the table above then
  takes those.
- On Qwen3-0.6B the as-built cut-off (count drifting to 1.2 to 2.0 times K) scored within 1% of the tracked one;
  on Qwen3-1.7B the tracked one is 10% to 14% better at its best rates. The drift mattered only there.

**Qwen3-1.7B grid (20,000 contexts, seed 42, test):** tracked cut-off 64 a layer 0.5957, 0.5234, 0.5191, 0.6355
at 1e-5, 3e-5, 1e-4, 3e-4; 128 a layer 0.4051, 0.3699, 0.4174, 0.5820. At the chosen rates the frozen form
(0.4726, 0.3498) is 9.0% and 5.5% below it, and it is 5.2% and 9.0% below top-k (0.5475, 0.4063). One seed.

## Qwen3-1.7B: the frozen form against top-k with the correction, three seeds (29 Nov, 01:50 UTC)

20,000 fresh contexts; the frozen form at 3e-5 (its best rate on validation), top-k at its chosen rates; test KL
(the validation differences are within 0.7 points of these). K on average over tokens for the frozen form. Six
postmortems and index lines written. Cost $4.54.

| Neurons a layer | Seed | Top-k with the correction | Frozen form | Difference |
|---|---|---|---|---|
| 32 | 42 | 0.7084 | 0.6288 | -11.2% |
| 64 | 42 | 0.5475 | 0.4726 | -13.7% |
| 64 | 0 | 0.5748 | 0.4761 | -17.2% |
| 64 | 1 | 0.5672 | 0.4635 | -18.3% |
| 128 | 42 | 0.4063 | 0.3498 | -13.9% |
| 128 | 0 | 0.4168 | 0.3586 | -14.0% |
| 128 | 1 | 0.4047 | 0.3526 | -12.9% |
| 256 | 42 | 0.2958 | 0.2593 | -12.3% |

- **64 a layer: means 0.4707 against 0.5632, -16.4%, lower in every seed: beats.**
- **128 a layer: means 0.3537 against 0.4093, -13.6%, lower in every seed: neither**, reported as it is.
- The same pattern as on Qwen3-0.6B (-15.7% and -13.9%). At the method's own rate of 1e-4 (seed 42 only):
  -10.2% at 64, +0.8% at 128.
- So against top-k the definition of done (Amendment 1, A) is met at 64 on both models and missed at 128 on
  both by one to one and a half points. Against the cut-off baseline (Qwen3-0.6B: -9.5% and -6.6%) it is not met.

## The tracked cut-off at 128 a layer on Qwen3-0.6B at its own rate (29 Nov, 02:45 UTC)

Seeds 0 and 1 at 3e-5: test 0.3061 and 0.3066 (seed 42: 0.3053). Three-seed mean 0.3060, against 0.3059 at
1e-4: the rate changes nothing. The frozen form (0.2856) is **6.7% below it**, lower in every seed (-7.5%,
-5.3%, -7.1%). The 128 row of the table above takes these. Cost $0.90 (with `topk` an update with tracking takes
0.5 s, not 1.1 s). Two postmortems and index lines written.

## Qwen3-1.7B: all three arms over three seeds (29 Nov, 04:00 UTC)

20,000 fresh contexts, test KL; each arm at its rate chosen on validation (top-k and the tracked cut-off 1e-4 at
32 and 64, 3e-5 at 128 and 256; the frozen form 3e-5). K on average over tokens for both mask arms. Six
postmortems and index lines written. Cost of the cut-off's seeds $6.40.

| Neurons a layer | Seed | Top-k with the correction | Tracked cut-off | Frozen form | Form against top-k | Form against the cut-off |
|---|---|---|---|---|---|---|
| 32 | 42 | 0.7084 | 0.6715 | 0.6288 | -11.2% | -6.4% |
| 64 | 42 | 0.5475 | 0.5191 | 0.4726 | -13.7% | -9.0% |
| 64 | 0 | 0.5748 | 0.5380 | 0.4761 | -17.2% | -11.5% |
| 64 | 1 | 0.5672 | 0.5423 | 0.4635 | -18.3% | -14.5% |
| 128 | 42 | 0.4063 | 0.3699 | 0.3498 | -13.9% | -5.5% |
| 128 | 0 | 0.4168 | 0.3746 | 0.3586 | -14.0% | -4.3% |
| 128 | 1 | 0.4047 | 0.3735 | 0.3526 | -12.9% | -5.6% |
| 256 | 42 | 0.2958 | 0.2659 | 0.2593 | -12.3% | -2.5% |

- **Against the cut-off baseline: 64 a layer, means 0.4707 against 0.5331, -11.7%; 128 a layer, 0.3537 against
  0.3727, -5.1%.** Lower in every seed, 15% at neither: neither.
- The cut-off baseline is 5.3% (64) and 8.9% (128) below top-k. The trained thresholds' share of the lead shrinks
  as the count grows: at 256 a layer the frozen form is 2.5% below the cut-off on this seed (5.1% on
  Qwen3-0.6B).

## Amendment 2, F: the remove-one ablation on both models (29 Nov, 04:10 UTC)

Seed 42, test KL at K on average over tokens, with the change against the frozen form in brackets (positive:
removing the component makes it worse). Qwen3-0.6B at 40,000 contexts, Qwen3-1.7B at 20,000. Four postmortems
and index lines written for the new Qwen3-1.7B runs. Cost $2.37.

| Removed | Qwen3-0.6B, 64 | Qwen3-0.6B, 128 | Qwen3-1.7B, 64 | Qwen3-1.7B, 128 |
|---|---|---|---|---|
| The frozen form | 0.3573 | 0.2823 | 0.4726 | 0.3498 |
| Thresholds not trained (tracked cut-off) | 0.3964 (+10.9%) | 0.3053 (+8.2%) | 0.5191 (+9.8%) | 0.3699 (+5.8%) |
| Cut-off units removed (old joint arm) | 0.3769 (+5.5%) | 0.2985 (+5.7%) | 0.5359 (+13.4%) | 0.3893 (+11.3%) |
| Kernel width 0.2 in place of 0.5 | 0.3570 (-0.1%) | 0.2872 (+1.8%) | not run | not run |
| Correction removed | 0.9546 (+167.1%) | 0.6404 (+126.9%) | 1.2174 (+157.6%) | 0.8119 (+132.1%) |

- **The correction** is worth by far the most on both models.
- **The thresholds' training** pays for itself everywhere: 6% to 11% (three-seed means: 9.5% and 6.7% on
  Qwen3-0.6B, 11.7% and 5.1% on Qwen3-1.7B).
- **The cut-off units** pay for themselves: 5% to 6% on Qwen3-0.6B, 11% to 13% on Qwen3-1.7B, where the old
  joint arm is worse than the cut-off baseline that trains no selection.
- **The kernel's width** does not: 0.2 and 0.5 are equivalent (round 6). It is a setting, not a component.
- The one-sided multiplier cannot be removed without losing the count; the two-sided control was worse (round 5).
- One seed each; on Qwen3-1.7B a difference under 14% between two single runs is not distinguishable by the
  noise rule, so the two smaller rows there are read with the three-seed tables above.

## Amendment 2, F: 160,000 contexts at 128 a layer on Qwen3-0.6B (29 Nov, 04:20 UTC)

Seed 42, test KL (validation in the postmortems), K on average for the two mask arms. Cost $3.55.

| Arm | 40,000 contexts | 160,000 contexts |
|---|---|---|
| Top-k with the correction | 0.3303 | 0.2698 |
| Tracked cut-off | 0.3058 | 0.2585 |
| The frozen form | 0.2823 | 0.2339 |
| Form against top-k | -14.6% | -13.3% |
| Form against the cut-off | -7.7% | -9.5% |

The lead over top-k holds with four times the text and stays under 15%. The cut-off baseline's own lead over
top-k shrinks (-7.4% to -4.2%) and the form's lead over the cut-off grows. All three arms are
still improving at the end. Three postmortems and index lines written.

## Amendment 2, F: 160,000 contexts at 128 a layer on Qwen3-1.7B; the loop closed (29 Nov, 10:20 UTC)

Seed 42, test KL: the frozen form 0.2694 against top-k with the correction's 0.3137, **-14.1%** (at
20,000 contexts 0.3498 against 0.4063, -13.9%). The frozen form's curve has flattened at the end of
its schedule (-0.3% over the last 10% of steps; not checked at a second rate, so not called converged); top-k is
still falling (-1.9%). Two postmortems and index lines written. Cost $7.37.

**The loop ends here.** Everything Amendment 2 asked for is run. The method is not done as Amendment 1 defines
it: against top-k it beats at 64 a layer on both models and is at 13.9% and 13.6% at 128; against the cut-off
baseline it is lower in every seed but 5% to 12%. No machine is live (the listing is empty). Spent under the
$200 cap: **$152.37** (credit $123.35 against a floor of $75.72); with the $11.32 before the cap was set, the
loop cost **$163.69**. Final report: `plans/archive/2026-11-27-improvement-loop-report.md`.

## Reopened: 32 and 256 a layer on three seeds (29 Nov, 22:00 UTC)

The lead author asked for the evaluations at 32 and 256 a layer to be finished. Until now the frozen form and the
cut-off baseline have seed 42 only there (and top-k too on Qwen3-1.7B). Launched: seeds 0 and 1 at both counts,
each arm at the rate it already uses (`configs/improve-edges/`): Qwen3-0.6B 8 runs (the frozen form, the tracked
cut-off; label `iled06`), Qwen3-1.7B 12 runs (top-k, the frozen form, the tracked cut-off; label `iled17`).
Nothing is tuned; the readings are "not worse on average" and the pass rule beside it. Planned cost **$4** and
**$9**. Credit $122.09 (floor $75.72). Checkpoints are fetched this time where the host allows.

Launched 22:19 UTC (15 machines) and 22:28 UTC (the last). Two machines of one Dutch host could not receive the
code: the transfer hung, and because a launch ships to one machine after another, the other machines waited
about 12 minutes rented and idle (about $1.20). The host is excluded; both machines were destroyed ($0.20).

## 32 and 256 a layer on three seeds: result (30 Nov, 00:40 UTC)

20 runs, 20 postmortems and index lines; every run within its predictions' order (the frozen form lowest, then
the cut-off, then top-k, on every seed). Checkpoints of all 20 are on the laptop. Cost $14.79 by the collectors
(planned $13); the account fell by $16.31 over the launch, and by $1.26 before it with nothing running (late
charges). Test KL, mean of three seeds, K on average for the two mask arms.

| Model | Neurons a layer | Top-k | Cut-off | The method | Against top-k, by seed | Mean | Against the cut-off, by seed | Mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 32 | 0.5455 | 0.5135 | 0.4557 | -16.0%, -15.8%, -17.5% | -16.5% | -11.2%, -10.7%, -11.9% | -11.3% |
| Qwen3-0.6B | 256 | 0.2539 | 0.2345 | 0.2252 | -12.8%, -9.6%, -11.5% | -11.3% | -5.1%, -1.9%, -4.9% | -4.0% |
| Qwen3-1.7B | 32 | 0.7188 | 0.6779 | 0.6326 | -11.2%, -11.7%, -13.0% | -12.0% | -6.4%, -7.0%, -6.7% | -6.7% |
| Qwen3-1.7B | 256 | 0.2956 | 0.2664 | 0.2600 | -12.3%, -10.9%, -12.9% | -12.0% | -2.5%, -2.2%, -2.6% | -2.4% |

"Not worse on average at 32 and 256" holds on both models against both baselines. The definition of done is
still not met (128 a layer against top-k; everything against the cut-off). The tables and the report are
regenerated; the tables now also carry the behaviour measures every run recorded (loss increase, top-1
agreement, per-layer reconstruction error, output shares, the count for a fixed KL).

## The main runs again, with their checkpoints kept (30 Nov, 03:04 UTC)

From the third wave of part B onward I collected runs without their checkpoints (two slow hosts had held finished
machines), so the frozen form and most baselines at 64 and 128 a layer have no saved weights, and the model-based
evaluations of `plans/archive/sound-evaluation-methods-2026.md` cannot be run on them. The lead author approved running
them again. `configs/improve-ck/`: the three arms at 64 and 128 a layer on three seeds, each config identical to
its first run but for the name (`-ck`); three runs whose checkpoints exist are skipped. Qwen3-0.6B 15 runs
(label `ilck06`, eight machines), Qwen3-1.7B 18 runs (label `ilck17`, eighteen machines). Checkpoints are
required before a machine is destroyed. Each repeat is compared with its first run. Planned cost **$7** and
**$14**; credit $105.77. Sparse probing and the circuit curves follow on these checkpoints.

Launched 03:17 to 03:36 UTC. Four of the 26 machines could not be used (transfers to two hosts hung; one never
became ready): dropped ($0.81), their hosts excluded, four replacements launched. The launch ships to one machine
after another, so each hung transfer held the rest; I cut a transfer once it had hung for two to three minutes.

## The repeats with checkpoints: result (30 Nov, 06:25 UTC)

All 33 are in with their checkpoints, and **each reproduces its first run exactly** (validation and test KL equal
to every stored digit, on both models and other machines). With the three checkpoints already held, the three
arms at 64 and 128 a layer on three seeds now have saved weights on both models (36 models); the 32 and 256
runs of seeds 0 and 1 have theirs too. 33 short postmortems and index lines written.

Cost: $23.54 by the collectors plus $2.16 for six machines dropped (hung transfers, a failed GPU check, one run
out of GPU memory as the second on a 22 GB card, run again); the account fell by $27.11, against a planned $21.
The tracked cut-off trains more slowly than I allowed for, and requiring checkpoints held finished machines while
one slow host uploaded. Credit **$78.66**, $2.94 above the floor. Nothing is rented until the lead author answers
on the floor and on the form of the circuit evaluation.

Prepared, not run: sparse probing accepts these runs and has a random-unit control (`scripts/sparse_probe.py
--ks 1 5 16 --random-seed 0`). MIB was read (hannamw/MIB-circuit-track): for Qwen2.5-0.5B it scores IOI and
MCQA only, its "neuron" is a dimension of a node's output in the residual stream, not an MLP hidden neuron, and
a circuit is one fixed set per task; the options this leaves were put to the lead author.

## Sparse probing and the circuit evaluation: go-ahead (30 Nov)

The lead author chose **MIB's data, metric, counterfactual ablation and CPR/CMD on Qwen2.5-0.5B with fixed sets
of MLP hidden neurons as the circuit**, and lowered the floor by about $20 (to **$56**) for probing and the
circuit runs.

**Sparse probing, launched now:** the 36 models (three arms, 64 and 128 a layer, three seeds, both models) and
the two unmasked models; 113 datasets of `sae-probes`, all MLP neurons at the last token, contexts cut to their
last 256 tokens, k = 1, 5 and 16, L1 logistic regression, test AUC; beside each probe the same number of units
drawn at random (one draw, seed 0). Each machine first probes three datasets as a full-size check. Nine machines
(labels `ilp06a` to `c`, `ilp17a` to `f`), checkpoints sent from the laptop. Planned cost **$11**.
What a difference means is fixed before the numbers: the audit's thresholds for one seed are 0.004 at k = 1 and
0.008 at k = 5; with three seeds an arm is ahead of another only if it is ahead in every seed and by more than
1.6 standard deviations of the seed-to-seed spread.

## The circuit evaluation: plan fixed before any number (30 Nov, 07:52 UTC)

**Protocol** (`src/lsae/experiments/circuits.py`, `scripts/circuits.py`, unit-tested on the test model), taken
from MIB's code (hannamw/MIB-circuit-track): Qwen2.5-0.5B; IOI (`mib-bench/ioi`, counterfactual
`s2_io_flip_counterfactual`, the code's default) and MCQA (`mib-bench/copycolors_mcqa`, `symbol_counterfactual`),
with the loader's filters; m = logit of the clean answer less the counterfactual's answer at the last token;
everything outside the circuit takes its activation on the counterfactual prompt at every position;
f = (m(C) - m(empty)) / (m(full) - m(empty)) on means; sizes 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100%; CPR and
CMD by MIB's trapezoids; CPR from the ranking by signed score, CMD from the ranking by absolute score. Rankings
are made on MIB's training rows only (1,000 of IOI's, all of MCQA's) and scored on the public test split.

**What differs from MIB, so the scores do not go in its table:** a circuit is one fixed set of MLP hidden neurons
(116,736 in all); attention is never ablated; a size is a share of MLP neurons, not of edges. MIB's own "neuron"
is a dimension of a node's output in the residual stream.

**Rankings:** how often each trained mask keeps a neuron on the task's clean prompts, ties by the activation gap
(the frozen form, the tracked cut-off, top-k, each at 64 a layer on three seeds and at 128 on seed 42);
attribution patching on the MLP neurons (gradient at the clean pass; integrated gradients, 5 steps); the mean
activation gap between clean and counterfactual; three random orders.

**Reading, fixed now:** an arm's ranking is better than another's on a task if its CMD is lower on all three
seeds at 64 a layer. The masks were trained to keep the model's output on general text per token, not to find a
task's circuit; if attribution, which is built for this, beats every mask ranking, that is reported as the
result. No choice is made on the test split; nothing is tuned.

**The masks:** `configs/improve-mib/`, 12 runs on Qwen2.5-0.5B exactly as on Qwen3-0.6B (40,000 fresh contexts,
the correction at 1e-4 for every arm, not tuned on this model), checkpoints kept; label `ilmib`, six machines.
Planned cost **$5**, then about **$1** of scoring. Credit $75.05 (floor $56).

## Qwen2.5-0.5B: the three arms, trained for the circuit evaluation (30 Nov, 09:30 UTC)

12 runs, checkpoints kept, postmortems and index lines written. Cost $4.36. Test KL; no rate was tuned on this
model, so this is a by-product, not a pass-rule comparison. K on average for the two mask arms.

| Neurons a layer | Seed | Top-k + correction | Cut-off + correction | The method |
|---|---|---|---|---|
| 64 | 42 | 0.6965 | 0.6430 | 0.5699 |
| 64 | 0 | 0.6773 | 0.6515 | 0.5729 |
| 64 | 1 | 0.7029 | 0.6384 | 0.5952 |
| 128 | 42 | 0.5160 | 0.4922 | 0.4426 |

At 64 a layer over three seeds: 0.6922, 0.6443, 0.5793; the method is -16.3% against top-k
and -10.1% against the cut-off, lower in every seed. The same order as on both Qwen3 models.

The circuit scoring was launched at 09:34 UTC on one machine (label `ilcirc`): a quick full-size check, then IOI
and MCQA on the public test split with the 12 masks' rankings, attribution, the activation gap and random orders.

## The circuit evaluation: result (30 Nov, 10:05 UTC)

Qwen2.5-0.5B, MIB's public test split, circuits of MLP hidden neurons; the full tables are generated in
`2026-11-27-improvement-loop-tables.md`. Quick full-size check passed first; scoring cost $0.27. Not comparable
with MIB's published scores (plan above). CMD, lower is better; masks at 64 a layer, mean of three seeds.

| Ranking of the MLP neurons | IOI (1,000 examples) | MCQA (50 examples) |
|---|---|---|
| Attribution, integrated gradients | 0.111 | 0.171 |
| Attribution | 0.169 | 0.220 |
| The method's mask | 0.271 | 0.421 |
| The cut-off baseline's mask | 0.306 | 0.366 |
| Top-k's mask | 0.367 | 0.346 |
| Activation gap | 0.544 | 0.302 |
| Random order | 0.627 | 0.619 |

By the rule fixed before the numbers (lower CMD on all three seeds):
- **IOI: the method's mask ranks neurons better than the cut-off baseline's and than top-k's** (differences by
  seed -0.023, -0.026, -0.057 and -0.074, -0.091, -0.122). At 10% of the MLP neurons its circuit restores 35% of
  the behaviour, against 21% and 9%.
- **MCQA: the method's mask is worse than top-k's** (+0.047, +0.115, +0.064) and not separated from the
  cut-off's (+0.065, +0.108, -0.006). 50 test examples; the three random orders alone span 0.575 to 0.681.
- **Attribution beats every mask ranking on both tasks**, as the plan allowed for: the masks were trained to
  keep the model's output on general text, not to find a task's circuit. Every mask ranking is far better than
  random (0.62 to 0.63).
- All 1,000 and 50 test examples were usable (no pair differed in length). With every MLP neuron patched and
  attention intact the logit difference is -5.33 (IOI) and -5.92 (MCQA) against 4.81 and 6.77 for the model: the
  MLP neurons alone carry the whole behaviour to the counterfactual's answer.

Next: a check of our data and metric handling against MIB's own loader (`scripts/mib_check.py`), on one machine.

Check against MIB's own loader (30 Nov, 10:08 UTC; `scripts/mib_check.py` with `MIB_circuit_track/dataset.py` from
a fresh clone): on both tasks our examples are MIB's one for one (1,000 and 50; no prompt or answer token
differs) and the model's mean logit difference computed from MIB's examples equals our `m_full` to every digit
(4.8143 and 6.7673). This checks the data and the metric, not the circuit scoring, whose units differ from MIB's
by design. Cost $0.04.

## Sparse probing: result (30 Nov, 12:40 UTC)

All 36 models and both unmasked models probed (113 datasets, k = 1, 5, 16, the random-unit control); the full
tables are generated in `2026-11-27-improvement-loop-tables.md`. Cost about $11.30 (collectors $8.59; two machines
released by hand $2.53; two dropped). Reading by the rule fixed before the numbers (ahead or behind only if so in
every seed and by more than 1.6 standard deviations of the seed-to-seed spread):

| Model | Neurons a layer | k | The method against top-k | Against the cut-off |
|---|---|---|---|---|
| Qwen3-0.6B | 64 | 1, 5, 16 | level, level, level | level, level, level |
| Qwen3-0.6B | 128 | 1, 5, 16 | level, **ahead** (+0.005), level | level, **ahead** (+0.006), level |
| Qwen3-1.7B | 64 | 1, 5, 16 | **behind** (-0.008, -0.011, -0.005) | level, level, **behind** (-0.005) |
| Qwen3-1.7B | 128 | 1, 5, 16 | level, **ahead** (+0.009), level | level, **ahead** (+0.008), level |

- **Probing does not separate the arms.** Differences are 0.001 to 0.011 AUC and change sign between settings.
  The one consistent cell is five units at 128 a layer (the method ahead on both models); at 64 a layer on
  Qwen3-1.7B the method is behind top-k at every k.
- Every sparse model is within about 0.03 AUC of the unmasked model (0.638 to 0.832 on Qwen3-1.7B, 0.653 to 0.813
  on Qwen3-0.6B): slightly above it with one unit, below it with sixteen. As on 26 Nov, sparsifying gives no
  probing gain; it costs little.
- The random-unit control is at chance for sparse models with one unit (0.500) because a random neuron is
  usually switched off; for the unmasked models it is 0.552 and 0.558. It is a weak control here and is reported
  as such.

Two mistakes of mine in this launch, both now fixed in the scratch helpers: the `--unmasked` flag swallowed the
run list on the two machines that also probed the unmasked model (their runs were restarted there), and my wait
loop on those machines matched its own command line, so three Qwen3-1.7B models never started and were probed on
a new machine. About $1 and two hours lost.

**Everything asked for on 30 Nov is done:** checkpoints kept for 36 models at 64 and 128 a layer (and the 20 at
32 and 256), sparse probing, and the circuit evaluation by MIB's protocol on Qwen2.5-0.5B. No machine is live.
Credit $61.65 (floor $56).

## Probing at 256 a layer on Qwen3-1.7B, and 512 if it is better (30 Nov; asked for by the lead author)

At 128 a layer with five units the method probes ahead of both baselines on both models, at 64 it does not: does
its standing improve with the count? Probed now: the six saved models at 256 a layer on Qwen3-1.7B (three arms,
seeds 0 and 1; seed 42's checkpoints at this count were not kept), same settings as before (k = 1, 5, 16, random
control). Two machines, labels `ilp256a` and `ilp256b`, planned **$3.50**.

**What "better" means, fixed before the numbers** (two seeds, so the three-seed rule cannot be used): the method's
AUC is above both baselines' in both seeds at k = 5, the cell where it was ahead at 128; or above both in both
seeds at two of the three k. If so, the three arms are trained at 512 a layer on Qwen3-1.7B on seeds 0 and 1
(each arm at 3e-5, its neighbour's rate, as at 256) and probed the same way: about **$8**, which takes credit to
about $50, under the $56 floor; the lead author's instruction ("if it's better, try 512") is taken as covering it.
If not, nothing more is run.

## Probing at 256 a layer on Qwen3-1.7B: result (1 Dec, 04:30 UTC)

Mean test AUC over the 113 datasets; the six saved models, seeds 0 and 1.

| Seed | Arm | k = 1 | k = 5 | k = 16 |
|---|---|---|---|---|
| 0 | Top-k + correction | 0.6580 | 0.7536 | 0.8174 |
| 0 | Cut-off + correction | 0.6520 | 0.7538 | 0.8205 |
| 0 | The method | 0.6611 | 0.7557 | 0.8225 |
| 1 | Top-k + correction | 0.6527 | 0.7516 | 0.8186 |
| 1 | Cut-off + correction | 0.6582 | 0.7539 | 0.8245 |
| 1 | The method | 0.6554 | 0.7521 | 0.8226 |

**Not better, by the rule fixed before the numbers.** The method is above top-k in both seeds at every k (by
0.0005 to 0.0051), but below the cut-off baseline in seed 1 at every k (by 0.0018 to 0.0028), so at no k is it
above both baselines in both seeds. The lead at five units seen at 128 a layer (+0.008 to +0.009) is not there
at 256 (+0.0013 against top-k, +0.0001 against the cut-off, on average). **512 a layer is not run.** The
method's probing does not improve with the count; the three arms stay within 0.01 AUC of one another at every
count probed (64, 128, 256), and all are closer to the unmasked model as the count grows (at 256: 0.82 with
sixteen units against 0.832).

Cost about $3.60 for five machines, three of which did not get as far as probing (one unreachable, one stuck
building its token file, one failed its set-up); seed 1's models were probed on the third machine. My watcher
did not flag the first drop, which cost two hours of waiting. No machine is live. Credit $58.81 (floor $56).

## 512 a layer on Qwen3-1.7B, asked for by the lead author (1 Dec)

The rule at 256 said not to run it; the lead author asked for it anyway. `configs/improve-p512/`: the three arms
at 512 a layer (8.33% of a layer), seeds 0 and 1, each at 3e-5, then probed as before. To avoid moving 1 GB
checkpoints, each seed's machine trains its three models and probes them in one job (labels `ilp512a`,
`ilp512b`). Planned cost **$5**; credit $58.81, so this goes under the $56 floor, to about $54.
**Prediction, before the numbers:** the three arms within 0.005 AUC of one another at every k, the method not
above both baselines in both seeds at k = 5; on KL the method's lead over the cut-off smaller than at 256.
The same rule as at 256 decides "better".

## 512 a layer on Qwen3-1.7B: result (1 Dec, 14:50 UTC)

Six models trained and probed (seeds 0 and 1). Mean test AUC over the 113 datasets, and test KL at K on average
(the two mask arms) or exactly K (top-k). The unmasked model: 0.6381, 0.7516, 0.8319.

| Seed | Arm | k = 1 | k = 5 | k = 16 | Test KL | Scale at scoring |
|---|---|---|---|---|---|---|
| 0 | Top-k + correction | 0.6591 | 0.7592 | 0.8242 | 0.2181 | 1.000 |
| 0 | Cut-off + correction | 0.6575 | 0.7542 | 0.8279 | 0.1944 | 0.997 |
| 0 | The method | 0.6640 | 0.7564 | 0.8270 | 0.1929 | 0.999 |
| 1 | Top-k + correction | 0.6601 | 0.7573 | 0.8266 | 0.2180 | 1.000 |
| 1 | Cut-off + correction | 0.6567 | 0.7618 | 0.8299 | 0.2003 | 1.000 |
| 1 | The method | 0.6564 | 0.7596 | 0.8288 | 0.1944 | 0.997 |

Method less each baseline, seeds 0 and 1: k = 1: against top-k +0.0049, -0.0037; against the cut-off +0.0065, -0.0003; k = 5: against top-k -0.0028, +0.0024; against the cut-off +0.0022, -0.0021; k = 16: against top-k +0.0028, +0.0021; against the cut-off -0.0009, -0.0012.

**Not better by the rule fixed at 256** (above both baselines in both seeds at k = 5, or at two of the three k).
The prediction logged before the numbers (the three arms within 0.005 AUC of one another at every k; the method
not above both in both seeds at k = 5) is **refuted in part**: the largest gap between any two arms in a seed is 0.0065.
On KL the method is -11.2% against top-k and -1.9% against the cut-off (two-seed means 0.2181, 0.1974, 0.1937); at 256 the lead over
the cut-off was 2.4%.

Cost: $5.80 for the two jobs and about $0.50 for three machines that did not get through set-up (two dropped by
the collector's 30-minute limit while building the token file, one unreachable). No postmortems were written for
these six runs beyond this entry; they have no digests. Credit **$52.45**, under the $56 floor as announced.
No machine is live.

## Qwen3-8B from the co-author's cluster (7 Dec)

Pulled from the private dataset `lsae-cluster` (everything but the checkpoints, 116 GB, which stay there): 24 runs on
Qwen3-8B, all finished, commit 3864c4c, clean tree, pinned token file, no failure in the queue logs. No hypothesis was
written before them and this log had no entry for them. Result (report, "Qwen3-8B on the co-author's cluster"): the
tracked cut-off is the best arm at every count (4.5% to 8.1% below top-k); the method does not beat top-k (-6.0% at
128 a layer; -1.0%, +54.9%, -8.7% by seed at 64) and is not lower on average than the cut-off. Cause, from
metrics.jsonl: the count overshoots to 2 to 3 times its budget in the first 1,000 updates, the multiplier to 14 to 49
and the thresholds to 2.0 to 2.6 times the cut-off; the one-sided multiplier cannot raise the count again, so every
method run ends 11% to 25% under budget (one collapsed to 46%) and is scored at a count it did not train at. At its own
count the method is 4.7% to 7.8% below top-k and level with the cut-off (seed 42). Digests, postmortems and index lines
written for all 24. Nothing tuned on this model; the form is frozen, so no repair was run.

## The count control on Qwen3-8B repaired (7 to 8 Dec; asked for by the lead author, about $20)

Plan and rules: `2026-12-07-count-control-8b.md`. **Diagnosis (free):** in the cluster runs' logs the count is 2.9
times K at step 20 and 3.4 times at step 50 with the mean threshold still at 1.00 and 1.04; the tracked cut-off
baseline sees the same rise and absorbs it by step 100. So the units drift (H1), before the thresholds or the
multiplier do anything wrong. **One change:** the method's cut-off follows the batch (`track_cut: 0.05`, the
baseline's setting; `improve.tracked_form`), nothing tuned.

| Run (seed 42) | Result | Decision |
|---|---|---|
| Qwen3-0.6B, 64 a layer | validation 0.3652 against the method's 0.3605 (+1.3%; line 1.4%); count peak 1.09 K, multiplier peak 0.6 | no cost |
| Qwen3-1.7B, 64 a layer | validation 0.4655 against 0.4727 (-1.5%); count peak 1.10 K, multiplier peak 0.9 | no cost |
| Qwen3-8B, 64 a layer | count 1.00 K at the end (0.79), multiplier peak 1.7 (31.8), thresholds 1.04 (2.57); test 0.6329 as trained at 1.001 K against top-k 0.7162, tracked cut-off 0.6815, the method 0.7088 | keep |
| Qwen3-8B, 128 a layer | count 1.00 K (0.83), multiplier peak 1.4 (22.2), scale 1.000 (0.891); test 0.5370 against 0.6150, 0.5505, 0.5642 | keep |

All predictions written for the four runs are confirmed except one not measured (the 64 run's scoring scale). H2 (the
multiplier itself) refuted; H3 (nothing to learn at this scale) refuted at 64 and not supported at 128 (2.5% below
the cut-off, one seed).

**Mistakes of mine.** (1) Both Qwen3-8B machines' deadlines were sized from training time (7.1 hours) with 20
minutes for scoring; the scoring takes 1.75 hours (the cluster's own logs show 9.0 to 9.2 hours start to done, which
I did not read before choosing 540 minutes). The first machine destroyed itself after training and before
`final.json`. The collector's alert had fetched its checkpoint and logs 36 minutes earlier. The second machine's
deadline was moved in time; the first run's checkpoint was uploaded there and scored with the thresholds as trained
(`scripts/score_checkpoint.py --as-trained`), since a full scoring would have outrun the credit. Cost of the mistake:
about $1.80 and a run with `score.json` in place of `final.json`. (2) While restarting that scoring I ran `pkill -f`
with a pattern that was in my own command line, again; it killed my shell and nothing else. Process ids since.
(3) Credit ended at $0.70; the plan said it would not be run near zero.

Cost $19.76. Digests, postmortems and index lines for the four runs; the report has the section "The count control
repaired" with generated tables.

## Qwen3-14B, and both large models in a stable recipe (8 to 9 Dec; asked for by the lead author, $50)

Plan and rules: `2026-12-08-large-models.md`. **Hypotheses along the way:** (a) Qwen3-14B does not fit for three
separable reasons, none of them the model itself (confirmed: Adam's temporary, the probe's copies, autograd's
zero tensor per layer slice); (b) the runs that break do so at the rate (refuted: 2e-5 broke later and harder);
(c) they break after single updates with gradients 20 to 200 times the median, which Adam turns into a coherent
step (confirmed for the baselines' excursions and Qwen3-14B; a clip at 10 removes them); (d) the collapsed Qwen3-8B
seed is an instance of (c) (refuted: on the same batches the tracked run's gradients are 4 to 7; the collapse was
the count's failure alone).

| Run (stable recipe unless said) | Result | Decision |
|---|---|---|
| Qwen3-14B, 128 a layer, seed 42, four unclipped runs at 3e-5 and 2e-5 | all stopped by hand within 1,050 updates; three had left 1 nat for 3 or more | every arm clipped at 10 |
| Qwen3-14B, 128 a layer, seed 42 | the method 0.5201, tracked cut-off 0.5675 (-8.4%) | keep |
| Qwen3-14B, 64 a layer, seed 42 | 0.6616 against 0.7020 (-5.8%) | keep |
| Qwen3-8B, 128 a layer, seed 42 | the method 0.5390 (first recipe 0.5370); the cut-off's run lost before scoring (training KL 5.2% above the method's) | keep; the cell is the cluster's |
| Qwen3-8B, 64 a layer, seed 0 (the collapsed cell) | 0.6438 (1.1149 collapsed; first-recipe top-k 0.7197, cut-off 0.6878) | keep |
| Short runs of every arm on Qwen3-14B at 128 and 256 | fit: 66.5 to 71.1 GiB | the cluster's list takes all four counts |
| Downstream tasks at full size | Qwen3-14B: out of memory at 8,192 tokens a batch, 6 minutes and 41 GiB at 2,048; Qwen3-8B: 10 minutes in one go | batch sizes set by model |

**For the cluster:** 72 runs with downstream tasks from one command; an instruction file an agent can follow; its
check and a real start run on a rented card at the final code; a fresh agent's dry run of the instruction, 25
findings fixed. **Mistakes of mine** are listed in the report's section. Cost $46.05 of $50.69.

