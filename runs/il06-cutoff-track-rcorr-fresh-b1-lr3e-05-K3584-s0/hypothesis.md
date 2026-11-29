---
parent: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42
change: seed 0 in place of 42 (the data order changes with it)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s0
mask_alone: none
previous_best: none
---
## Hypothesis

The tracked cut-off baseline at 128 a layer at the rate its grid picked on validation (3e-5: 0.3054 against 0.3069 at 1e-4), seed 0, so its three-seed mean is at its own best rate.

## Predictions

- within 1% of this seed's run at 1e-4 (0.3075 and 0.3086)
- the scale at scoring within 2% of 1
