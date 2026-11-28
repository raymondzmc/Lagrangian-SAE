---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
change: Qwen3-1.7B in place of Qwen3-0.6B (64 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 0.0001
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

## Predictions

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4
