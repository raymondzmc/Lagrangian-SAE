---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
change: no trained correction: the frozen form's thresholds and multiplier alone, dropped neurons at their mean
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2, E: the frozen form without the correction, against top-k alone and the earlier mask alone.

## Predictions

- below top-k alone by a wide margin (the mask alone beat top-k alone by 44% to 75% on 26 Nov)
- within 10% of the earlier mask alone, or better: the cut-off units matter less without a correction to train beside
- far above the frozen form with the correction
