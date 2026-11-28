---
parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
change: seed 1 in place of 42
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K3584-s42
---
## Hypothesis

The second count the definition of done names. At 128 a layer the old joint arm is 10.1% below the baseline at seed 42; at 154 a layer (round 2, old text) the cut-off thresholds were 13.0% below where the old arm was 4.0%.

## Predictions

- below this seed's baseline by 15% or more
- the gain over the old joint arm is larger at 128 than at 64 (it grew from 64 to 154 a layer in what has been seen)
- the count ends within 1% of K
