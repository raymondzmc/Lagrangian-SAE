---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
change: 160,000 contexts in place of 40,000, every context read once
baseline: il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Top-k with the correction at 160,000 contexts at 128 a layer: the matched-token baseline of the frozen form's long run. Seed 42.

## Predictions

- about 18% below its 40,000-context value (0.3339), as at 64 a layer (0.4304 to 0.3510)
- still improving at the end
