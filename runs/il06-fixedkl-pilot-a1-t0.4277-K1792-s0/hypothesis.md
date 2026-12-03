---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: attempt 1's controller unchanged, seed 0 (data order 0)
baseline: il06-topk-pub-reconskip-fresh-b1-K1792-s42
mask_alone: none
previous_best: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
---
## Hypothesis

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the same target on another seed.

## Predictions

- pass: validation KL within 2% of 0.4277 (0.4191 to 0.4363) and the count within 10% of step 2's 39.5 a layer (35.6 to 43.5)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end
