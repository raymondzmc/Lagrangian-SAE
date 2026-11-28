---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: the baseline at 64 a layer on the extended token file, 2 times 40,000 contexts (20.4M tokens), each read once; the correction at 0.0001
baseline: il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: none
---
## Hypothesis

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

## Predictions

- lower than the same rate at 1 times the tokens; round 2's pair at 5% gained 7.8% from doubling
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)
