---
parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
change: 128 neurons a layer on average (K = 3,584) in place of 64; the correction's rate is 0.0003 in place of 1e-4
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 128 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

## Predictions

- between top-k with the correction (0.3339) and the kept form (0.2898 at kernel width 0.2)
- 1e-4 is the best of the three rates, as for the other two arms (this run is worse than the run at 1e-4)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model
