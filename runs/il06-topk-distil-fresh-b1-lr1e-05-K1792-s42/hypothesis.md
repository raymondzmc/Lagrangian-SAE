---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

M1 of the published baselines. A masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms; training every weight has to route that through attention and the kept neurons.

## Predictions

- starts as top-k alone with zero fill, far above top-k alone with mean fill
- ends above top-k + trained correction (0.4310) and above the method (0.3632)
- still improving at the last step (the rate does not decay)
