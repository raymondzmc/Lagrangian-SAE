---
parent: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42
change: 297,000 contexts in place of 160,000: every context of the extended file's training pool, once (7.4 times the old budget; B4's last leg)
baseline: il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

B4's stop rule: no run at 4 times the tokens had flattened (the baseline's validation KL was still falling by 1.2% and 5.7% over its last 20% of tokens). This is the longest run the fresh text allows.

## Predictions

- lower than at 4 times (0.3510); doubling gave 7.6% and then 11.8% at rate 1e-4
- converged by the rule (under 1% over the last 20% of tokens)? Expected: only at 3e-5, if at all
- at this length 3e-5 is at least as good as 1e-4 (at 4 times it was 2.8% behind)
