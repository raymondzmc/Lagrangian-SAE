---
parent: il06-joint-fresh-b4-lr0.0001-K1792-s42
change: 297,000 contexts in place of 160,000: every context of the pool once
baseline: il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

B4's last leg for the joint arm. Its lead over the baseline was 11.5%, 14.7% and 11.0% at 1, 2 and 4 times the tokens (each arm at its best rate).

## Predictions

- lower than at 4 times (0.3125)
- lead over il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42 between 9% and 16% again: the ordering of 5,000 steps holds to the longest run
- if the lead falls under 4.3% (the line for one seed), the selection's value does not survive the baseline's convergence
