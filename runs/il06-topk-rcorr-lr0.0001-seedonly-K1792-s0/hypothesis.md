---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: the seed is 0 in place of 42; the data order stays 42 and nothing else changes
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B1, noise from the seed alone. Nothing in this arm draws random numbers (the correction starts at the identity and at zero, top-k is fixed), so the seed should change nothing but the order of floating-point sums on the GPU.

## Predictions

- validation and test KL within 0.5% of the reference
- if they differ by more, something in the run depends on the seed that I do not know of
