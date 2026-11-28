---
parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
change: each update is two batches of 4 contexts whose gradients are added, the count's penalty applied to each half, in place of one batch of 8
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

The brief asks whether Qwen3-1.7B's half batches matter before a result there is trusted. This is that set-up on Qwen3-0.6B, where the full batch also fits: the old joint arm, the same contexts an update.

## Predictions

- within 4.3% of the full-batch run (0.3807): the half batches do not matter
- more than 4.3% above it: every 1.7B comparison carries that handicap for the arms with a count penalty, and the baseline does not
- the count ends within 1% of K
