---
parent: il06-joint-K4312-s42
change: 64 neurons a layer on average (K = 1,792) in place of 154; thresholds at 0.1, the correction at 1e-4
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: none
---
## Hypothesis

Set-up check B1 for the joint arm, and its reference at the main count. Not a comparison with the baseline yet: that waits for the noise and the learning curves.

## Predictions

- reaches the count within 2% of K
- validation KL at exactly K between the 1% joint run's 0.473 and the 5% one's 0.297
- still improving at the end: yes
