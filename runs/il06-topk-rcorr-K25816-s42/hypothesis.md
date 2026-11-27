---
parent: nq06-topk-uniform+rcorr-lr1e-05-K25816-s42
change: the tuned baseline of 26 Nov run again with the probe on; nothing else changes
baseline: il06-topk-rcorr-K25816-s42
mask_alone: il06-mask-K25816-s42
previous_best: nq06-M-dual+rcorr-joint-K25816-s42
---
## Hypothesis

Reference run at 30%: uniform top-k with the trained correction. It should reproduce the run of 26 Nov and show how fast the correction fits and how much of each layer's output the bypass carries (explanation B of round 1).

## Predictions

- validation KL at exactly K within 2% of the run of 26 Nov (same config and seed)
- correction_recon_change_from_start and correction_skip_norm reach 90% of their final value before step 2500
- output_share_from_bypass is higher at 1% and 5% than at 30% (B); if it is under 0.2 at 5%, B is weakened
- still improving at the end: no (if yes, every arm is under-trained and round 2 must lengthen all of them)
