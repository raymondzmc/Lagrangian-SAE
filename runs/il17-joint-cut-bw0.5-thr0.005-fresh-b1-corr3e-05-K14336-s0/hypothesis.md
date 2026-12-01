---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s0
change: 512 neurons a layer (K = 14,336, 8.33% of a layer) in place of 256; the rate is 256's, not tuned at this count
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K14336-s0
mask_alone: none
previous_best: none
---
## Hypothesis

Trained to be probed: the lead author asked for 512 a layer although the method was not better at 256 by the rule fixed there. Does the method's probing improve with the count?

## Predictions

- on KL the order of the arms is unchanged and the method's lead over the cut-off baseline is smaller than at 256 (2.4% there)
- on probing the three arms are within 0.005 AUC of one another at every k and nearer the unmasked model than at 256
