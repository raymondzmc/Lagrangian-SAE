---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

M3 (P) of the published baselines. The bands were never trained, and a band symmetric in percentile spends half a skewed neuron's budget on its weak side.

## Predictions

- the count with every layer masked is above K before any rescaling
- at exactly K the KL is far above every arm with a trained correction, and below top-k alone (2.63 at 64 a layer)
