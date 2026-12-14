---
parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
change: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
mask_alone: none
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

## Predictions

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)
