---
parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: 32 neurons a layer (K = 896, 0.52% of a layer) in place of 64; the rate is 64's, not tuned at this count
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Top-k with the correction at 32 a layer on Qwen3-1.7B, seed 42. No new method.

## Predictions

- above the run at 64 a layer (0.5480); under-trained
