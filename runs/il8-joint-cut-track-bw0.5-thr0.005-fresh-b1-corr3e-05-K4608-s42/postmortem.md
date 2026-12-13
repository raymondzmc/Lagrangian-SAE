# Postmortem: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42

The method with its cut-off following the batch, Qwen3-8B, 128 a layer, seed 42. Parent:
`il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42` (cluster). Plan: `plans/archive/2026-12-07-count-control-8b.md`.
Scored by the run itself (`final.json`, commit beb0ae6, clean tree, the pinned token file); its machine's deadline
was moved by 95 minutes so that the scoring could finish. Validation and test were printed together by the table
script; nothing was chosen on either.

## 1. Health

- Constraint met (observed): count over the last 500 steps 1.00 K (parent 0.83 K); the scale solved at scoring is
  1.000 (parent 0.891); 50-step means between 0.989 and 1.025 K from step 1,000 on.
- No NaN. 24 of 139 windows with a spike; one step (1,028) at 1.55 K.
- Still improving at the end: -2.0% on the probe over the last 10% of steps. Under-trained.
- The probe took 2,760 of 26,100 seconds (over the 10% allowed, digest h), as on the cluster.

## 2. Timeline (observed)

- Count 1.66 K at step 10, 1.26 K at step 20, 1.05 K at step 50; mean of steps 150 to 200: 0.97 K.
- Multiplier peak 1.4 (parent 22.2); under 1 from step 150.
- Mean threshold 1.01 at step 400, 1.04 at the end (parent 2.37); 0.176 of their start moved (digest f).
- Correction's matrices at 90% by step 2,100; thresholds at 90% of their movement by step 2,150.

## 3. Comparison (seed 42)

| | Top-k | Tracked cut-off | The method (parent) | This run |
|---|---|---|---|---|
| Validation KL at exactly K | 0.6140 | 0.5558 | 0.5683 | 0.5387 |
| Test KL at exactly K | 0.6150 | 0.5505 | 0.5642 | 0.5370 |
| Top-1 agreement, test | 0.6517 | 0.6684 | - | 0.6722 |
| Loss increase, test (nats) | 0.3696 | 0.3180 | - | 0.3059 |

Against top-k -12.7% on test (-12.3% on validation); against the tracked cut-off -2.5% (-3.1%); against the parent
-4.8% (-5.2%).

## 4. Predictions

1. Count within 10% of K by step 200: **confirmed** (0.97). Never above 2 K after step 20: **confirmed** (highest
   1.55 K, one step).
2. Multiplier peak under 10: **confirmed** (1.4).
3. Mean threshold at the end between 0.8 and 1.3: **confirmed** (1.04).
4. Count within 2% of K over the last 500 steps and scale within 0.98 to 1.02: **confirmed** (1.00; 1.000).
5. Test KL below the parent's 0.5642 and top-k's 0.6150: **confirmed** (0.5370).
6. (Open) more than 2% below the tracked cut-off's 0.5505: **yes, by little**: 2.5% on test, 3.1% on validation.

## 5. Where the difference comes from

62 to 137 neurons a token in each of the first 18 layers (137 in layer 0, 62 in layer 1) and 112 to 196 in each of
the last 18. Overlap with top-k 0.587.

## 6. Surprises

The gain over the untrained cut-off is much smaller here (2.5%) than at 64 a layer (7.1%). On the smaller models
the same gain also shrinks with the count (9.5% then 6.7% on Qwen3-0.6B, 11.7% then 5.1% on Qwen3-1.7B, three
seeds), so the direction is the known one; the size at 128 on this model is inside what one seed can move (the
tracked cut-off's own seeds span 0.5505 to 0.5641).

## 7. Verdict

**Keep.** The control is repaired at 128 a layer as at 64. The lead over top-k is back to the smaller models' size
(12.7%); over the untrained cut-off it passes the plan's 2% line narrowly, on one seed. Three seeds are needed
before the gain over the cut-off at this count is a claim.
