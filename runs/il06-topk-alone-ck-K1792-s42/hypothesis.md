---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

A reference row of the published-baselines table, not a new arm: top-k alone was run at 64 and 128 a layer and never scored on the benchmarks.

## Predictions

- at 64 and 128 a layer the test KL is the reported run's (2.6327 and 1.4917) to three decimals
- benchmark accuracy near chance at 32 a layer
