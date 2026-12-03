---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: the 100-step full-size check of attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer), thresholds starting from 128 a layer
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
---
## Hypothesis

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the 128 target.

## Predictions

- runs without error for 100 steps (a check; no pass reading)
- -
