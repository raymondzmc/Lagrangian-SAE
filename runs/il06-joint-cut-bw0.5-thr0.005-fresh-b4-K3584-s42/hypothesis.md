---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
change: 160,000 contexts in place of 40,000, every context read once
baseline: il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2, F: the frozen form at 160,000 contexts at 128 a layer on Qwen3-0.6B. Seed 42.

## Predictions

- the lead over top-k at the same tokens stays near the 14.5% of 40,000 contexts on this seed (at 64 a layer it stayed: 16.8% then 16.1%)
- still improving at the end
