---
parent: il06-joint-K4312-s42
change: one trained threshold a layer (28 numbers) in place of one a neuron; magnitudes are measured in the layer's mean scale, so inside a layer the largest magnitudes are kept
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

F: the joint arm's lead should survive, or grow, when the selection is forced to rank by magnitude and may only learn the split across layers and let the count vary by token.

## Predictions

- kept_share_inside_own_count_topk is 1.00 throughout (it cannot rank otherwise)
- F true: at or below the joint arm's 0.297 with 28 trained selection numbers against 86,016
- F false: nearer the uniform baseline's 0.309 than the joint arm; if it is above il06-topk-jointalloc-rcorr-K4312-s42 (0.302), a count that varies by token costs something
- the split across layers it learns resembles the joint run's (more in layers 16 to 21 and 26, fewer in 1 to 9)
