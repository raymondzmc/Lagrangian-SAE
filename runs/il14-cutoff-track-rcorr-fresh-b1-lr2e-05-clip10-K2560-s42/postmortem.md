# Postmortem: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42

The tracked cut-off baseline on Qwen3-14B, 64 a layer, seed 42, 20,000 contexts, the stable recipe. Rented A100 80
GB, commit 98a5a77, clean tree. The comparator of
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

## 1. Health

- Fit: peak 71.1 GiB; 3.96 hours of training.
- Count 1.00 K over the last 500 steps (64 in every layer); scoring scale 1.005. (The digest's "reached the count:
  no" is the probe's two contexts at the last step, +1.6%.)
- No NaN. 9 of 139 windows with a spike (single batches at 3.0, 2.9 and 2.2 nats at steps 2,000, 2,150 and 2,550).
  Highest 50-step mean after step 100: 1.07 nats. 1.4% of updates clipped; largest gradient norms before the clip
  201 (step 142), 130 (step 612), 93 (step 835), median 3.8.
- Not improving on the probe at the end (-0.75% over the last 10% of steps).

## 2 and 3. Timeline and comparison

Training KL by 500 steps from step 500: 0.958, 0.909, 0.937, 0.851, 0.828, 0.767, 0.736, 0.721, 0.708. Validation
KL at exactly K 0.6974, test 0.7020; top-1 agreement 0.6325; loss increase 0.4671 nats. Layer 39 alone costs 0.168
nats, 9 times the median layer.

## 4. Predictions

1. No 50-step window above 2 nats after step 100: **confirmed** (1.07).
2. Peak memory under 78 GB: **confirmed** (71.1 GiB).
3. Below top-k by 4% to 9%: **not measured** (top-k not run on this model).

## 7. Verdict

**Baseline.** A clean run of the comparator. Its checkpoint was kept on the machine to score the downstream tasks
at full size (the first time on this model).
