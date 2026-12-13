# The method's count control on Qwen3-8B: diagnosis and one repair (7 Dec 2026)

Asked by the lead author on 7 Dec: use the remaining credit (about $20) to fix the failure reported in
"Qwen3-8B on the co-author's cluster" of `2026-11-27-improvement-loop-report.md`. This unfreezes the method's form
for one change. Rules of the improvement loop apply (validation for every choice, test for the reported number,
hypothesis before a run, postmortem after). State: `2026-12-07-count-control-8b-state.md`.

## Diagnosis (free: the cluster runs' own logs, `runs/il8-*/metrics.jsonl`)

Count over K, multiplier and mean threshold (in cut-off units; starts at 1) at single steps, seed 42 at 64 a layer unless said (one batch each, so noisy):

| Step | Qwen3-8B, the method | Qwen3-8B, the method, seed 0 (collapsed) | Qwen3-8B, tracked cut-off | Qwen3-1.7B, the method | Qwen3-0.6B, the method |
|---|---|---|---|---|---|
| 10 | 2.04, 1.7, 1.00 | 1.96, 1.4, 1.00 | 1.66 | 1.05, 0.2, 1.00 | 1.30, 0.5, 1.00 |
| 20 | 2.92, 4.2, 1.00 | 2.57, 3.6, 1.00 | 1.33 | 1.44, 0.8, 1.00 | 1.35, 0.9, 1.00 |
| 50 | 3.35, 11.2, 1.04 | 3.23, 11.3, 1.04 | 1.09 | 1.78, 2.9, 1.00 | 1.38, 2.1, 1.01 |
| 100 | 2.19, 18.7, 1.21 | 2.37, 19.6, 1.22 | 1.00 | 1.56, 6.3, 1.07 | 1.08, 3.1, 1.10 |
| 400 | 1.06, 31.5, 2.02 | 1.64, 33.9, 2.04 | 0.98 | 0.87, 7.4, 1.38 | 0.97, 2.3, 1.21 |
| 1000 | 0.95, 29.9, 2.49 | 2.31, 191.9, 2.57 | 1.01 | 0.98, 2.5, 1.40 | 0.95, 0.8, 1.29 |
| 2500 | 0.82, 15.8, 2.58 | 0.64, 232.2, 3.65 | 0.95 | 0.97, 0.2, 1.38 | 1.01, 0.3, 1.31 |
| 4999 | 0.75, 0.0, 2.57 | 0.45, 114.1, 3.64 | 0.98 | 0.96, 0.1, 1.37 | 0.98, 0.1, 1.26 |

Observed:

1. **The count rises before the thresholds move.** On Qwen3-8B it is 2.9 times K at step 20 and 3.4 times at step 50
   with the mean threshold at 1.00 and 1.04. The thresholds' rate is still warming up. What grows is the activations:
   the correction's first updates enlarge them, and the method's cut-offs are fixed at calibration.
2. **The baseline that tracks its cut-off sees the same rise (1.66 times at step 10) and absorbs it by step 100.**
3. **The multiplier integrates the excess** (31 by step 400; 3 to 8 on the smaller models) and pushes the thresholds
   to 2.5 times the cut-off. About 2.3 of that is needed just to offset the larger activations.
4. **Nothing brings the count back.** The multiplier takes until step 4,000 to unwind and does nothing below K; the
   thresholds stay at 2.57 from step 1,500 on while the count sits at 0.75 to 0.83 of K.
5. The same chain is visible, smaller, on Qwen3-1.7B (1.78 times at step 50; thresholds end at 1.37) and Qwen3-0.6B.
6. Seed 0 at 64 a layer: at step 400 to 700 the KL jumps from 0.8 to 4.6 and the count to 3.8 times K; the
   multiplier reaches 235. A second excursion of the activations, met by the same control.

## Explanations and what each predicts for the repair below

- **H1, drift (optimisation of the correction changes the units).** The cut-off units stop meaning "the layer's
  cut-off" within 50 updates. Predicts: with the cut-off following the batch, the count is back within 10% of K by
  step 200 with the multiplier's peak under 10 and the mean threshold between 0.8 and 1.3 at the end; the run ends
  within 2% of K; the scale solved at scoring is within 0.98 to 1.02.
- **H2, the control itself (one-sided, slow to unwind).** Predicts: with tracking the multiplier still winds up above
  15 and the run still ends more than 5% under K. Then the repair is a two-sided or faster multiplier.
- **H3, the thresholds learn nothing at this scale** (5.1 million tokens for 442,368 thresholds, one rate carried
  over). Predicts: the control holds but the KL stays within 2% of the tracked cut-off baseline's on the same seed.
  The method at its own count was level with that baseline, which is what H3 says; but there the thresholds spent the
  run offsetting the drift, which H1 says is why.

## The one change

`improve.tracked_form`: the method with `mask.track_cut: 0.05`, the baseline's own setting. Each layer's cut-off
moves 5% of the way, every batch, to the magnitude that would keep K / layers neurons a token on that batch.
Thresholds, kernel, multiplier, rates: unchanged. Not tuned. (A unit test holds the configs to this one difference.)

## Runs, in order, and how they are read (fixed before any is run)

| Run | Model | Why | Read |
|---|---|---|---|
| `il06-joint-cut-track-…-K1792-s42` | Qwen3-0.6B, 64 a layer | Full-size check of the path; does tracking cost anything where the method works | Validation KL at K against the method's 0.3605: "no cost" if not more than 1.4% higher (the data-order noise) |
| `il17-joint-cut-track-…-corr3e-05-K1792-s42` | Qwen3-1.7B, 64 a layer | The same, where the drift is larger | Against 0.4727: "no cost" if not more than 4.7% higher |
| `il8-joint-cut-track-…-corr3e-05-K2304-s42` | Qwen3-8B, 64 a layer | The repair | Control: H1's predictions. KL: test KL at K against the cluster's same-seed arms (top-k 0.7162, tracked cut-off 0.6815, the method 0.7088) |
| `il8-joint-cut-track-…-corr3e-05-K4608-s42` | Qwen3-8B, 128 a layer | The same at the second count (top-k 0.6150, tracked cut-off 0.5505, the method 0.5642) | As above |

- **Control repaired**: mean count over the last 500 steps within 2% of K and the scoring scale within 0.98 to 1.02.
- **Lead restored**: control repaired and the test KL below the tracked cut-off's on the same seed by more than 2%
  (that baseline's own seeds span 1.3%). Within 2%: "level" (H3 stands). One seed: an indication, not the pass rule.
- **Early stop**: a Qwen3-8B run is stopped if at step 400 the count averaged over steps 300 to 400 is above 1.3 K
  or the multiplier is above 15: the repair has failed and the rest of the run would buy nothing.
- The second Qwen3-8B run starts only if the first passes the early check and the credit left covers it with $2 spare.

## Money

Credit $20.46 at the start; never to be run to zero (a machine out of credit loses its results). Planned: the two
small runs on one RTX 4090, about $1; each Qwen3-8B run about 7.5 hours on an A100 80 GB at about $0.95 an hour,
about $7.50. Total planned $16. Each launch is announced with its cost first.
