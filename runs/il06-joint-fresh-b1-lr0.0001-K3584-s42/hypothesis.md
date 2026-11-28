---
parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
change: 128 neurons a layer on average (K = 3,584) in place of 64; thresholds at 0.1, the correction at 0.0001
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Reference: the joint arm's grid at 128 a layer. At 64 it leads the baseline by 11% to 15%; at 154 a layer on the old text (5%) the lead was 4%, inside the noise.

## Predictions

- compare with il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- the lead at 128 lies between the 64-a-layer one (11.5% at this budget) and the 154-a-layer one (4%)
