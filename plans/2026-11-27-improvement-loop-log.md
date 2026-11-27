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

### A sixth explanation, written at 23:40 UTC while two runs were still training

Written after reading 14 digests and before `il06-maskfrozen-rcorr-K4312-s42` and `il06-random-rcorr-K4312-s42`
had finished (the first failed at its first step for lack of GPU memory and was started again at 23:26 UTC).

| | Family | Explanation | If true | If false |
|---|---|---|---|---|
| F | What the model class wants | Once the correction re-aims what the kept neurons write (its re-mixing matrix moves far from the identity), the best selection is close to magnitude ranking, as for a dictionary with a trained decoder. The thresholds start far from it (every neuron kept on the same share of tokens: at step 0 only 0.65 of kept neurons are inside the top c magnitudes of their token and layer) and creep towards it under gradients that are noise at the batch size (half-batch sign agreement 0.50 at every deep point). | The joint run's kept set moves towards top-k during training (observed: overlap with top-k 0.29 to 0.50, share inside own-count top-k 0.65 to 0.76) while the mask-alone run's does not (0.63 to 0.66). **Prediction for the run still training:** the finished mask's thresholds, fixed under a trained correction, are worse than the uniform top-k baseline, not better. | The fixed-mask run beats the baseline. |

### Result

(to be filled in after the postmortems)
