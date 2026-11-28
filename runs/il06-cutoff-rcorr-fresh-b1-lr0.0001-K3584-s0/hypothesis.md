---
parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
change: seed 0 in place of 42 (the data order changes with it)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s0
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s0
---
## Hypothesis

The cut-off baseline's second and third seed at 128 a layer, at 1e-4 (the rate both other arms use on this model; if the grid on seed 42 picks another rate for this arm, these two are run again at it).

## Predictions

- within 3% of seed 42
- between this seed's top-k with the correction and the kept form
