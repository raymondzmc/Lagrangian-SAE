---
parent: il06-topk-rcorr-K4312-s42
change: the selection is the finished mask-alone run's thresholds, fixed, in place of uniform top-k; the correction trains as in the baseline
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: nq06-M-dual+rcorr-joint-K4312-s42
---
## Hypothesis

Separates A from B and C. If the mask-alone selection is better than top-k once a correction is trained on it, the joint arm's shortfall is an optimisation problem (A): the thresholds never get there when trained together.

## Predictions

- A true: validation KL at exactly K at least 15% below the baseline's and below the joint run's
- A false (B or C): within 5% of the baseline, or above it
- output_share_from_bypass below the baseline's if the mask's selection leaves less for the bypass to do
- the scale for exactly K is that of the mask-alone run (thresholds are fixed), so active_count stays within 1% of K
