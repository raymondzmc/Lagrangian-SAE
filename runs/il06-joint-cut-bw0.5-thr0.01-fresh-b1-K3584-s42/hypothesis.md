---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
change: the thresholds' rate is 0.01 in place of 0.005, with the kernel's width 0.5
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

Round 5: the rate 0.01 alone was 0.7% below the kept form at 128 (inside what can be read) and 2.7% above it at 64. With a wider kernel each step's gradient is less noisy, so a higher rate may be usable. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

## Predictions

- within 1% of the width-0.5 run
- 1% or more below it: with less noise the thresholds can move faster
