---
parent: il06-topk-rcorr-K4312-s42
change: the 154 neurons kept in each layer are drawn at random per token in place of the 154 largest; the correction trains as in the baseline
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: none
---
## Hypothesis

Tests B from the other side: how much any selection matters under the correction. Between this run and the baseline lies everything a better selection could gain or lose.

## Predictions

- B true: validation KL within 15% of the baseline's, so no selection rule can beat top-k by 15% here
- B false: KL close to the run with no neurons kept and far above the baseline
- output_share_from_kept_neurons far below the baseline's (random neurons are mostly near their mean)
