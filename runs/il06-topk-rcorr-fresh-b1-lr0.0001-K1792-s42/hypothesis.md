---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: the baseline at 64 a layer on the extended token file, 1 times 40,000 contexts (10.2M tokens), each read once; the correction at 0.0001
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: none
---
## Hypothesis

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

## Predictions

- within 2% of the same run on the old 40,000 contexts where one exists (0.4345 at 1e-4, 0.4695 at 3e-5, 0.4679 at 3e-4): the text is new, the amount the same
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)
