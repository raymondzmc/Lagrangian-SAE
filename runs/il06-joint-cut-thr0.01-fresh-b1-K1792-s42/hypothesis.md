---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: the thresholds' rate is 0.01 in place of 0.005
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

The third value of the thresholds' rate (0.002, 0.005, 0.01), the same size of grid as the baseline's rate had. 0.002 was 4.9% worse than 0.005 because the count fell under K; at 154 a layer 0.02 was 3% worse than 0.005.

## Predictions

- within 4.3% of the rate-0.005 run (0.3581): the optimum is flat between 0.005 and 0.01
- the count ends within 1% of K (no sag at a higher rate)
- if it is more than 4.3% below 0.3581, the rate is raised again before anything is confirmed
