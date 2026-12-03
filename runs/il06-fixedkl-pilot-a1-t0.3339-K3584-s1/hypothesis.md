---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer), thresholds starting from 128 a layer, seed 1 (data order 1)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
---
## Hypothesis

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the 128 target.

## Predictions

- pass: validation KL within 2% of 0.3339 (0.3272 to 0.3406) and the count within 10% of step 2's 83.1 a layer (74.8 to 91.4)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end
