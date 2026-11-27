---
parent: il06-topk-jointalloc-rcorr-K4312-s42
change: a trained scale per neuron inside each layer's top-k (log scale at rate 0.01), under the same split of K across layers
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

F with the half of C that held: the joint run's split gave 2.3%; if learned scales give more on top, the two add.

## Predictions

- at step 0 it is il06-topk-jointalloc-rcorr-K4312-s42
- F true: below that run (0.302) by the same margin il06-scaled-lr0.01-K4312-s42 is below the baseline, so below the joint arm's 0.297
- F false: within 2% of 0.302
