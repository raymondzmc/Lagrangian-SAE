---
parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
change: 256 neurons a layer on average (K = 7168) in place of 64; thresholds at 0.1, the correction at 1e-4
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Reference: the joint arm at 256 a layer.

## Predictions

- not above il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- at 32 a layer the lead is at least the 64-a-layer one; at 256 it is smaller (the 5% result)
