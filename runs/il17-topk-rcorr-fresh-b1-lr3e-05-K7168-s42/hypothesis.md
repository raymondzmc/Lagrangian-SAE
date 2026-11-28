---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
change: 256 neurons a layer (K = 7,168, 4.17% of a layer) in place of 128; the rate is 128's, not tuned at this count
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Top-k with the correction at 256 a layer on Qwen3-1.7B, seed 42. No new method.

## Predictions

- below the run at 128 a layer (0.4049); under-trained
