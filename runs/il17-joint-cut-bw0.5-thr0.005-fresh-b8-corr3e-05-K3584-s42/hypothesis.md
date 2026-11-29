---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
change: 160,000 contexts in place of 20,000, every context read once
baseline: il17-topk-rcorr-fresh-b8-lr3e-05-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2, F: the frozen form at 160,000 contexts at 128 a layer on Qwen3-1.7B (eight times this model's budget). Seed 42.

## Predictions

- below top-k at the same tokens by about the 13.9% of 20,000 contexts on this seed
- far below its own 20,000-context value (0.3487): this model's runs are the most under-trained
