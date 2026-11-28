---
parent: il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42
change: the thresholds' rate is 0.002 in place of 0.005, with the count held from both sides
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

At 64 a layer the rate 0.002 with the old control was at 0.3755, its count 6.6% under K. With the count held, is the slower rate the better one? At 64 a layer, seed 42: baseline 0.4304, kept form 0.3581 (16.8% lower, count 0.9% under K at the end).

## Predictions

- the count ends within 0.5% of K
- below 0.3755 by 3% or more (the count's sag was the whole problem)
- below the kept form's 0.3581 if slower thresholds select better
