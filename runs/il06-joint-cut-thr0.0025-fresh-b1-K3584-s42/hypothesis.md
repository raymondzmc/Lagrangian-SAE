---
parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
change: the thresholds' rate is 0.0025 in place of 0.005 (the count's control unchanged)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

The thresholds' rate grid at 128 a layer (0.0025, 0.005, 0.01), the same size as the baseline's grid for its rate; at 64 a layer 0.002 was 4.9% worse than 0.005, with its count 6.6% under K. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

## Predictions

- within 3% of the kept form
- 0.005 stays the best of the three; the count ends more than 2% under K
