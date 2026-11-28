---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
change: the correction's rate is 3e-5 in place of 1e-4, with the kernel's width 0.5
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

Round 5 left the correction's rate inconclusive for this form: 3e-5 was 1.4% better on validation and 0.3% on test. A combined run with the kept width. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

## Predictions

- within 1% of the width-0.5 run: the rate is not a lever, and 1e-4 stays
- 1% or more below it on validation: the two changes add
