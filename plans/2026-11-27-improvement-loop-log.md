# Improvement loop: round log

The brief is `plans/2026-11-27-improvement-loop.md`. One section per round: hypotheses, experiment, result,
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

### Result

(to be filled in after the postmortems)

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
