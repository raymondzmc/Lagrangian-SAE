---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
change: the kernel's width is 1.0 of the layer's cut-off in place of 0.5
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

Round 5: wider was better at every step (0.2907 at width 0.1, 0.2898 at 0.2, 0.2837 at 0.5), which says the thresholds' gradient is limited by noise, not bias. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

## Predictions

- below the width-0.5 run by 1% or more if noise still limits at 0.5
- above it if the bias of so wide a kernel (half to one and a half times the threshold) now costs more than the noise it removes
