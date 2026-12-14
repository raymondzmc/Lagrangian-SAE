---
parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
change: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
mask_alone: none
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

## Predictions

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method
