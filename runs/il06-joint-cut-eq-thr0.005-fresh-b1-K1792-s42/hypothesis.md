---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: the count is held at K from both sides (a signed multiplier on the relative distance from K)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

The same single change as at 128 a layer, at the main setting, where the kept form already passes. At 64 a layer, seed 42: baseline 0.4304, kept form 0.3581 (16.8% lower, count 0.9% under K at the end).

## Predictions

- not worse than the kept form by more than 1%
- the count ends within 0.5% of K
