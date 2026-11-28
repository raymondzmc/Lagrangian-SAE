---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
change: seed 0 in place of 42 (the data order changes with it)
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5 at 64 and at 128 on seed 42: 0.4727 and 0.3487, 13.7% and 13.9% below top-k with the correction). 64 a layer, seed 0.

## Predictions

- below this seed's top-k with the correction; by 10% to 17%
- the count ends within 1% of K
- under-trained
