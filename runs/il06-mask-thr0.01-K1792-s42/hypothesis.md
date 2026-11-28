---
parent: il06-mask-K4312-s42
change: 64 neurons a layer on average (K = 1,792) in place of 154; thresholds at 0.01, no correction
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

For B4: the thresholds keep the rate chosen for the mask alone, and no mask-alone run exists at this count. The two-rate procedure of 21 Nov: the lower validation KL at exactly K is kept.

## Predictions

- at 1% and at 5% the rate 0.1 was chosen; expected here too
- compare with il06-mask-thr0.1-K1792-s42
