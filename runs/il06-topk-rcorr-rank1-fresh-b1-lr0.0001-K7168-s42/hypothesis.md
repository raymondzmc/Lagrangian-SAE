---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
change: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42
---
## Hypothesis

M2 of the published baselines. The re-mixing matrix and the bypass already do most of what a term that reads only which neurons are kept can add, so the term changes little.

## Predictions

- test KL within 2% of top-k + trained correction at this count and seed (0.2539 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2252)
