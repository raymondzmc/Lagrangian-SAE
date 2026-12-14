---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
change: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42
---
## Hypothesis

M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.

## Predictions

- test KL about where top-k + trained correction is (0.2539), above the fixed cut-off and the method (0.2252)
- the count drifts above K while the correction trains, as the fixed cut-off's did
