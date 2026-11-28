---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: 256 neurons a layer (K = 7168) in place of 64
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B6: the baseline at each new count, to set beside the correction with no neuron kept (1.56 nats). The bypass lead stays closed only where the gap is large.

## Predictions

- validation KL far below 1.56 at every count; the smallest gap at 32 a layer, where it is expected near the 1% baseline's 0.557
- the rate 1e-4 is not tuned at this count: the number is a reference for the gap, not a tuned baseline
