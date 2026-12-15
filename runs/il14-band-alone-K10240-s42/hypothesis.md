---
parent: il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K10240-s42
change: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
baseline: il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K10240-s42
mask_alone: none
previous_best: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K10240-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-14B: the same arm, built from this model's tuned top-k + trained correction run.

## Predictions

- worse than top-k alone at this budget, as on Qwen3-0.6B
