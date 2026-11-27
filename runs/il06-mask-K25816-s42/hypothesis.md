---
parent: nq06-M-dual-lr0.01-K25816-s42
change: the mask alone of 26 Nov run again with the probe on; nothing else changes
baseline: il06-topk-rcorr-K25816-s42
mask_alone: il06-mask-K25816-s42
previous_best: none
---
## Hypothesis

Reference run at 30%: the learned thresholds with no correction. It shows what the mask's gain over top-k is made of: its split of K across layers, or which neurons it keeps inside a layer (explanation C).

## Predictions

- validation KL at exactly K within 2% of the run of 26 Nov
- kept_share_inside_own_count_topk: above 0.9 means the mask ranks like top-k inside a token and layer and its gain is the split across layers (C); under 0.7 means the gain is neuron choice
- kept_overlap_with_topk well under 1 and per-layer active_count far from uniform (the run of 26 Nov kept 92 to 277 a layer at 5%)
- selection_movement_from_start keeps growing past step 1000
