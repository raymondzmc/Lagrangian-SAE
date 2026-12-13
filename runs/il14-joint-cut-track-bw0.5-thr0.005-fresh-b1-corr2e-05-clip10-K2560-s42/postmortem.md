# Postmortem: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42

The method with its cut-off tracked on Qwen3-14B, 64 a layer (0.37% of a layer), seed 42, 20,000 contexts, the
stable recipe (2e-5, clip at 10, the frozen model in half precision). Rented A100 80 GB, commit 98a5a77, clean tree,
the pinned token file. Compared with `il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42`. Top-k at this
count on this model has not run. Plan: `plans/archive/2026-12-08-large-models.md`. Sections 1 to 6 were written from the
training log and the digest; the scores were printed together by the table script.

## 1. Health

- Fit: peak 69.2 GiB; 4.13 hours of training, of which 0.91 is the probe.
- Count (observed): 1.00 K over the last 500 steps; scoring scale 1.003; highest 50-step mean in the first 1,000
  steps 1.16 K; multiplier peak 1.0, 0.18 at the end; mean threshold 1.08.
- No NaN. 8 of 139 windows with a spike (single batches at 3.6, 2.5 and 2.2 nats at steps 1,050, 1,750 and 2,150).
  Highest 50-step mean of the training KL after step 100: 1.19 nats. 4.3% of updates clipped; gradient norms before
  the clip of 656 (step 1,090), 403 (step 1,325) and 395 (step 801), median 3.7.
- Not improving on the probe at the end (-0.6% over the last 10% of steps); the training KL still falls (0.682, then
  0.668).

## 2. Timeline

- Over steps 1,000 to 1,500 the training KL rises to 1.049 (0.917 before, 0.914 after): the stretch that holds the
  three largest gradients of the run. The cut-off's run does not rise there (0.909) and rises in the next window
  (0.937). With the clip, each is back within 500 updates; without it, runs of this model did not come back.
- The correction's matrices are at 90% of their final change by step 2,100, the thresholds by step 2,400.
- Below the cut-off's run in every 500-step window from step 2,000: 0.831 against 0.851, 0.783 against 0.828, 0.740
  against 0.767, 0.701 against 0.736, 0.682 against 0.721, 0.668 against 0.708.

## 3. Comparison (seed 42)

| | Tracked cut-off | This run | Difference |
|---|---|---|---|
| Validation KL at exactly K | 0.6974 | 0.6576 | -5.7% |
| Test KL at exactly K | 0.7020 | 0.6616 | -5.8% |
| Training KL, last 500 updates | 0.708 | 0.668 | -5.6% |
| Top-1 agreement, test | 0.6325 | 0.6422 | |
| Loss increase, test (nats) | 0.4671 | 0.4245 | |

## 4. Predictions

1. No 50-step window above 2 nats after step 100: **confirmed** (1.19).
2. Count (peak under 1.35 K, multiplier under 5, mean threshold 0.9 to 1.2, last 500 steps within 2% of K, scale
   0.98 to 1.02): **confirmed** (1.16; 1.0; 1.08; 1.00; 1.003).
3. Peak memory under 78 GB: **confirmed** (69.2 GiB).
4. Test KL below the tracked cut-off's by 3% to 10%: **confirmed** (5.8%). Below top-k's: **not measured**.

## 5. Where the difference comes from

27 to 54 neurons a token in each of the first 20 layers, 48 to 140 in each of the last 20 (the cut-off keeps 64
everywhere).

## 6. Surprises

- The gain over the cut-off is smaller at 64 a layer (5.8%) than at 128 (8.4%) on this model. On the two small
  models and on Qwen3-8B it was the other way round.
- More of this run's updates were clipped (4.3%) than of any other clipped run's (1.3% to 2.7%).

## 7. Verdict

**Keep.** On Qwen3-14B the method is below the tracked cut-off at both counts run on seed 42 (5.8% and 8.4%). One
seed; top-k not run.
