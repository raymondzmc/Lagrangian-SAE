---
parent: il06-joint-K4312-s42
change: the thresholds' learning rate is 0.03 in place of 0.1; the correction's stays 1e-4
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

G: the joint arm was never tuned. A threshold rate chosen for the mask alone may be too high beside a correction that needs thousands of steps.

## Predictions

- G true: at least 5% below the joint arm's 0.297, with kept_change_from_previous_log at the end under the joint arm's 0.21 per 100 steps
- G false: within 2% of 0.297
- selection_movement_from_start smaller than the joint arm's 1.08; if the count no longer reaches K within 1%, the multiplier cannot hold it at this rate
