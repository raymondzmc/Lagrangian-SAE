---
parent: il06-topk-rcorr-K4312-s42
change: 64 neurons a layer (K = 1,792, 2.08% of a layer) in place of 154; the correction at 1e-4, 8 contexts an update, 5,000 updates
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B3 and B1 (Amendment 1): the baseline at the main count, middle rate, current batch. The reference of the noise pairs and of the batch-level comparison.

## Predictions

- validation KL at exactly K between the 1% baseline's 0.557 (31 a layer) and the 5% baseline's 0.309 (154 a layer)
- still improving at the end: yes, as at 1% and 5% (under-trained by the amendment's rule)
- of the three rates at this level, 1e-4 is the best or within 3% of the best (it was chosen at 1% and at 5%)
