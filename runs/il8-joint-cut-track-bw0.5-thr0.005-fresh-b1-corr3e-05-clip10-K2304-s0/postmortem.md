# Postmortem: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0

The method with its cut-off tracked on Qwen3-8B, 64 a layer, **seed 0**, 20,000 contexts, the stable recipe (3e-5,
clip at 10, the frozen model in half precision). Rented A100 80 GB, commit 1d3aa1f, clean tree, the pinned token
file. This is the cell whose run collapsed on the cluster on 5 Dec
(`il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0`). Its baselines on this seed are the cluster's runs of
that day, in the first recipe (not clipped, single precision). Plan: `plans/archive/2026-12-08-large-models.md`. Sections 1
to 6 were written from the training log, read at step 649 and at the end, and the digest.

## 1. Health

- Fit: peak 45.7 GiB; 2.17 hours of training, of which 0.52 is the probe.
- Count (observed): 1.00 K over the last 500 steps; scoring scale 0.999; highest 50-step mean in the first 1,000
  steps 1.27 K (steps 0 to 49), then 0.95 to 1.01 K; multiplier peak 1.7, 0.14 at the end; mean threshold 1.04.
  The collapsed run: 6.41 K, 192, 3.64, and 0.46 K at the end.
- No NaN. 16 of 139 windows with a spike (single batches at 3.0, 2.6 and 3.0 nats at steps 180, 2,950 and 3,650).
  Highest 50-step mean of the training KL after step 100: 1.16 nats. 1.6% of updates clipped; gradient norms before
  the clip of 254 and 217 (steps 174 and 173), 125 (step 218) and 106 (step 2,091), median 3.7.
- Still improving at the end (-1.7% on the probe over the last 10% of steps). Under-trained, as every arm is.

## 2. Timeline

- Steps 0 to 49: the count's one excursion (1.27 K), absorbed by the tracked cut-off within 50 steps.
- Steps 392 to 410, where the collapsed run met gradient norms of 658 and 1,803 and went to 8 K and 6 to 11 nats:
  gradient norms of 4 to 7 here, training KL 0.76 to 1.16, count 0.98 to 0.99 K.
- The correction's matrices are at 90% of their final change by step 2,100, the thresholds by step 2,300.
- Training KL by 500 steps from step 500: 0.973, 0.911, 0.857, 0.825, 0.775, 0.727, 0.700, 0.660, 0.650.

## 3. Comparison (seed 0, 64 a layer)

| | Top-k, first recipe | Tracked cut-off, first recipe | The method without tracking, first recipe | This run |
|---|---|---|---|---|
| Validation KL at exactly K | 0.7309 | 0.6946 | 1.1267 | 0.6484 |
| Test KL at exactly K | 0.7197 | 0.6878 | 1.1149 | 0.6438 |
| Training KL, last 500 updates | 0.7288 | 0.6931 | 1.14 | 0.6498 |
| Top-1 agreement, test | 0.6264 | 0.6316 | | 0.6471 |
| Loss increase, test (nats) | 0.4729 | 0.4405 | | 0.4022 |

This run against top-k: -10.5% on test (-11.3% on validation). Against the tracked cut-off: -6.4% (-6.7%).
Not like for like: the baselines were not clipped and top-k's run on this seed went through a 50-step window at 2.2
nats.

## 4. Predictions

1. No 50-step window above 2 nats after step 100, steps 390 to 410 included: **confirmed** (1.16).
2. Count (peak under 1.35 K, multiplier under 5, mean threshold 0.9 to 1.2, last 500 steps within 2% of K, scale
   0.98 to 1.02): **confirmed** (1.27; 1.7; 1.04; 1.00; 0.999).
3. Test KL between 0.62 and 0.66, below both baselines of this seed: **confirmed** (0.6438 against 0.6878 and
   0.7197).
4. Peak memory under 50 GB: **confirmed** (45.7 GiB).

## 5. Where the difference comes from

26 to 54 neurons a token in each of the first 18 layers, 48 to 123 in each of the last 18 (the cut-off keeps 64
everywhere).

## 6. Surprises

- **The collapse's large gradients were its own.** The hypothesis listed two failures in the collapsed run: the
  count's overshoot, and gradients of 658 and 1,803 at steps 395 and 401, read as outlier batches. On the same
  batches this run's gradients are 4 to 7. In the collapsed run the multiplier stood at 33 at those steps, the
  penalty term (2 to 7 nats) was several times the KL, and the thresholds were at twice the cut-off; the gradients
  came out of that state. Tracking the cut-off removes the state, and the clip had nothing to do at those steps.
  The collapse is therefore one failure, the count's, and not an example of an outlier update breaking a run.
- On seed 42 the same arm at this count scored 0.6329 in the first recipe (as trained); this seed is 1.7% higher,
  inside the baselines' own spread across seeds (1% at this count).

## 7. Downstream tasks (the first on a large model; no baseline beside it)

`behaviour.json`, scored on this checkpoint at full size in 10 minutes (plus 97 seconds for the unmodified model's
answers), with the benchmark passes at 4,096 tokens a batch. Its test KL, 0.6438, is the run's own. Agreement with
the unmodified model: ARC-Easy 0.773, HellaSwag 0.722, MMLU 0.401 (its accuracies 0.702, 0.550, 0.394 against the
unmodified model's 0.835, 0.764, 0.706). Logit difference kept: IOI 0.670, MCQA 0.029. KL on the second text 0.910.
The MCQA figure is far below every small-model run's (0.9 and above) and is not understood; nothing is concluded
from it until a baseline has been scored the same way.

## 8. Verdict

**Keep.** The cell that collapsed holds its budget with the cut-off tracked and is below both first-recipe baselines
of its seed. With seed 42, the method in the tracked form has now held its count in all five large-model runs it
has had. Next: the cluster's 72 runs, which give this cell its like-for-like baselines.
