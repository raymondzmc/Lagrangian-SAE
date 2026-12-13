# Postmortem: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, 20,000 contexts, the correction at 2e-5, every
update's gradient norm clipped at 10, the frozen model in half precision. Rented A100 80 GB, commit 292a701, clean
tree, the pinned token file. The comparator of `il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42`.
Plan: `plans/archive/2026-12-08-large-models.md`.

## 1. Health

- Fit: peak 71.1 GiB; 3.83 hours of training.
- Count 1.00 K over the last 500 steps; scoring scale 1.004.
- No NaN. 10 of 139 windows with a spike; no 50-step window above 0.89 nats after step 100. 2.7% of updates were
  clipped; gradient norms before the clip of 364 (step 813), 564 (step 1,831) and 670 (step 4,242), median 3.8.
- Still improving at the end: -3.3% on the probe over the last 10% of steps. Under-trained.

## 2 and 3. Timeline and comparison

Training KL by 500 steps from step 500: 0.793, 0.740, 0.779, 0.746, 0.686, 0.631, 0.608, 0.590, 0.574. A rise at
steps 1,500 to 2,500 (0.779, 0.746 after 0.740) that the method's run does not have; the largest clipped gradients
of the run fall there (steps 1,793 to 1,831). Validation KL at exactly K 0.5659, test 0.5675; top-1 agreement
0.6647; loss increase 0.3492 nats.

## 4. Predictions

1. No 50-step window above 2 nats after step 100: **confirmed** (0.89).
2. Peak memory under 78 GB: **confirmed** (71.1 GiB).
3. Below top-k by 4% to 9%: **not measured** (top-k not run at this count on this model).

## 6. Surprises

Three updates with gradients 100 to 180 times the median, all clipped, none followed by more than a single batch
above 2 nats. Without the clip this arm had 1,483 and 713 at steps 857 and 859 when it was stopped.

## 7. Verdict

**Baseline.** A clean run of the comparator.
