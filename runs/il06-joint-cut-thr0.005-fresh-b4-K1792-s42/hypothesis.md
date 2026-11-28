---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: 160,000 contexts in place of 40,000, every context read once
baseline: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-fresh-b4-lr0.0001-K1792-s42
---
## Hypothesis

B5 showed the old joint arm's lead over the baseline is the same at every length. The kept form has only been seen at 40,000 contexts; this is its point at four times the tokens. The baseline at 160,000 contexts is at 0.3510 (rate 1e-4) and the old joint arm at 0.3125.

## Predictions

- 15% or more below the baseline at 160,000 contexts: under 0.2984
- below the old joint arm at 160,000 contexts (0.3125) by about the 5.9% seen at 40,000
- if its lead over the baseline falls under 12%, the kept form's gain at 40,000 contexts was partly a faster start (it starts at magnitude ranking)
