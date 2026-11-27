---
parent: il06-joint-K4312-s42
change: the correction has no bypass from the MLP's input: re-mixing matrix and offset only
baseline: il06-topk-remix-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

Tests B: without the bypass the thresholds should matter again. Compare with il06-topk-remix-K4312-s42, not with the baseline.

## Predictions

- B true: at least 15% below il06-topk-remix-K4312-s42 at exactly K, a larger lead than the joint arm has over the baseline with the bypass
- B false: the lead over il06-topk-remix-K4312-s42 is as small as with the bypass (under 10%)
- selection_movement_from_start larger than in il06-joint-K4312-s42, and kept_overlap_with_reference_mask higher
