---
parent: il06-joint-cut-eq-thr0.005-fresh-b1-K3584-s42
change: the thresholds' rate is 0.002 in place of 0.005, with the count held from both sides
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

At 64 a layer the rate 0.002 lost to 0.005 because the count fell 6.6% under K; with the count held from both sides that cannot happen, and the trend at higher rates (0.01 worse than 0.005, 0.02 worse than 0.005) says slower thresholds select better. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

## Predictions

- the count ends within 0.5% of K (no sag at the slow rate)
- below the two-sided run at rate 0.005 by 1% or more
- if it is above it, 0.005 is the best rate for a reason other than the count
