---
parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
change: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
mask_alone: none
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K1152-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

## Predictions

- far above every trained arm; a reference row
