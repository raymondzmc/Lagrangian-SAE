---
parent: il06-topk-rcorr-K25816-s42
change: K is split across layers as the joint run split it (il06-joint-K25816-s42: 415 to 1340 a layer) in place of 922 a layer
baseline: il06-topk-rcorr-K25816-s42
mask_alone: il06-mask-K25816-s42
previous_best: il06-joint-K25816-s42
---
## Hypothesis

H: at 30% the joint arm ranks almost as top-k does, so its 28% lead should be its split of K across layers.

## Predictions

- H true: within 5% of the joint run's 0.0632
- H false: nearer the uniform baseline's 0.0875; the lead is then the count varying by token or the choice of neurons
- single_layer_kl falls in the layers given more neurons
