---
parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: the data order is 0 in place of 42; the seed stays 42
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The paired noise on the second model, from the data order (the seed alone changed nothing on Qwen3-0.6B, where nothing draws random numbers; the same code runs here).

## Predictions

- within 3% of the reference; on Qwen3-0.6B the data order moved the baseline by 1.4%
- half as many contexts an update as on Qwen3-0.6B, so the noise may be larger
