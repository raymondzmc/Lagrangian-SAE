---
parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
change: the kernel's width is 0.5 of the layer's cut-off in place of 0.2
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

B2 found a threshold's gradient from one batch has about a seventieth of its noise's power as signal: a wider kernel gives each threshold a gradient from more tokens (less noise, more bias). At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

## Predictions

- wider is better if noise is what limits the thresholds: 0.5 below the kept form, 0.1 above it
- the opposite order if bias is the limit
- within 1% of the kept form either way: the width is not a lever
