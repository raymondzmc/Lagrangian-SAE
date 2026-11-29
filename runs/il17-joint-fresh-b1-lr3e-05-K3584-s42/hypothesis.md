---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
change: thresholds in each neuron's own scale at rate 0.1 and kernel width 0.2 (the old joint arm) in place of the layer's cut-off at 0.005 and 0.5
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Remove-one on Qwen3-1.7B, 128 a layer: the frozen form without its cut-off units. Seed 42.

## Predictions

- above the frozen form (0.4727 at 64, 0.3487 at 128) by 3% to 8%, as on Qwen3-0.6B (5.9% at 64)
- the count ends within 2% of K
