---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: the thresholds are not trained: they stay at the layer's cut-off (every threshold 1), so there is no multiplier; only the correction trains
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

The remove-one ablation of the thresholds' training. What is left is top-k's ranking with a count that varies by token and layer as the calibration cut-offs set it, and nothing learned about the selection. Round 3: one learned threshold a layer is at 0.3906, the kept form at 0.3581, the baseline at 0.4304.

## Predictions

- the count drifts from K as the correction trains (round 1's fixed mask drifted 26% over), and is brought to K by a scale at scoring
- between the baseline (0.4304) and one threshold a layer (0.3906): a count that varies by token helps even with nothing learned
- if it is within 4.3% of the kept form (under 0.374), the thresholds' training adds nothing and the method is the cut-off rule alone
- if it is at the baseline or above, the varying count is worth nothing without a learned split
