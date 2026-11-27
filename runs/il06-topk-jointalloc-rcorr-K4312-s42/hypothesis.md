---
parent: il06-topk-rcorr-K4312-s42
change: K is split across layers as the joint run of 26 Nov split it (nq06-M-dual+rcorr-joint-K4312-s42), in place of 154 a layer; inside a layer the largest magnitudes are kept as before
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: nq06-M-dual+rcorr-joint-K4312-s42
---
## Hypothesis

Tests C: is the learned split of K across layers the part of the mask worth having under a correction? Top-k inside each layer, the learned split between layers, the count exact at every token.

## Predictions

- C (the split is the gain): validation KL at exactly K at or below the joint run's, and below the baseline's
- C false: within 3% of the baseline, so the split across layers does not matter under the correction
- if this run is above the baseline, the learned split is worse than uniform once a correction is trained, which would explain part of the joint arm's shortfall
- single_layer_kl falls in the layers given more neurons (16 to 21) and rises in the layers given fewer
