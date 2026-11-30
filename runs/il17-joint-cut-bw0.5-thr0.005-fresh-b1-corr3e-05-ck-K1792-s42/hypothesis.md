---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
change: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
baseline: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

## Predictions

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)
