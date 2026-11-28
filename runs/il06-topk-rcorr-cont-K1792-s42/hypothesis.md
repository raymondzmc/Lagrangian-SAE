---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: starts from the finished baseline and trains 40,000 more contexts (another order) at a constant 1e-5, the rate the first run ended on; no second warm-up
baseline: il06-topk-rcorr-cont-K1792-s42
mask_alone: none
previous_best: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

The baseline's side of the warm-start pair: what 40,000 more contexts at the floor rate are worth. Round 2's warm start warmed the rate up again and gained nothing.

## Predictions

- probe KL at step 0 equals the finished baseline's last value and never rises above it by more than 3%
- ends below 0.4304; the baseline at 80,000 contexts on one schedule is at 0.3978
