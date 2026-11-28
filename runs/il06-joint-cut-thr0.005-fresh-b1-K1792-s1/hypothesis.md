---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: seed 1 in place of 42 (the data order changes with it)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K1792-s1
---
## Hypothesis

Confirmation of round 3's kept change at the main setting. At seed 42 the cut-off thresholds were 16.8% below the baseline and 5.9% below the old joint arm.

## Predictions

- below this seed's baseline (0.4357) by 15% or more: under 0.3703
- below this seed's old joint arm (0.3788) by more than 2.9% (the line for three-seed means)
- the count ends within 1% of K
