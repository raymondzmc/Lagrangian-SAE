---
parent: il06-joint-K4312-s42
change: 10,000 steps in place of 5,000 (a second pass over the 40,000 training contexts)
baseline: il06-topk-rcorr-10k-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

E: does the joint arm's lead over the baseline change when both train twice as long? Compare with il06-topk-rcorr-10k-K4312-s42.

## Predictions

- more than 5% below the 5,000-step joint arm's 0.297
- lead over the 10,000-step baseline: wider than 4% if the thresholds need longer than the correction, narrower if the baseline gains more from length
- kept_share_inside_own_count_topk above the 5,000-step run's 0.758 (F: the drift towards magnitude ranking continues)
