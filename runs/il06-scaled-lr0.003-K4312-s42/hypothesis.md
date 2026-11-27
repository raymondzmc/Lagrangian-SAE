---
parent: il06-topk-rcorr-K4312-s42
change: each layer's top-k ranks by magnitude times a trained scale per neuron (its log trained at rate 0.003 from 0, with the correction); still exactly 154 a layer at every token
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

F: under the correction the best selection is near magnitude ranking, so start there and learn the departures. At step 0 this run is the baseline.

## Predictions

- validation_kl at step 0 equals the baseline's (1.64) and kept_overlap_with_topk is 1.00 at step 0
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309; kept_share_inside_own_count_topk stays above 0.9 (a small departure that pays)
- F false, nothing to learn: within 2% of the baseline with selection_movement_from_start under 0.05
- F false, noise: above the baseline, with kept_overlap_with_topk falling steadily (the scales random-walk away from a good start); expected first at the highest rate
- selection_gradient_half_batch_sign_agreement near 0.50, as for thresholds
