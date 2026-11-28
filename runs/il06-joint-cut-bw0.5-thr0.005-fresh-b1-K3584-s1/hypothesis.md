---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
change: seed 1 in place of 42
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s1
---
## Hypothesis

Confirmation at 128 a layer of round 5's kept change (kernel width 0.5). At seed 42 it is 15.0% below the baseline on validation, at the pass line.

## Predictions

- below this seed's kept-form run (0.2893 at seed 0, 0.2909 at seed 1) by 1% or more
- 15% below this seed's baseline is within reach only if the gain is at least the 2.1% seen at seed 42
