---
parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
change: the correction's rate is 0.0003 in place of 1e-4
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

The kept form has used the correction's rate tuned for the baseline and the old joint arm (1e-4, the best of three for both at 128). This is its own grid, the same three values. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

## Predictions

- 1e-4 stays the best of the three, as for the other two arms
