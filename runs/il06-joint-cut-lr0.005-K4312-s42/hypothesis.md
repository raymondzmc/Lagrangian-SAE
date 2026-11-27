---
parent: il06-joint-K4312-s42
change: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.005), so the mask starts as a magnitude cut-off per layer; before, each neuron was measured in its own mean magnitude and started kept on the same share of tokens
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

F: the joint arm's thresholds spend the run moving towards magnitude ranking from a start far from it. Started at magnitude ranking, the same arm should end lower.

## Predictions

- at step 0: kept_share_inside_own_count_topk is 1.00 and validation_kl is near the baseline's 1.64, not the joint arm's 3.56
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309, with kept_share_inside_own_count_topk still above 0.9 at the end
- F false: at the joint arm's value or above; if the kept set drifts away from top-k (share under 0.8) and the KL is no better, the pull towards top-k seen in round 1 was not the whole story
- reached the count: within 1% of K, as the joint arm
