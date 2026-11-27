---
parent: il06-topk-rcorr-K4312-s42
change: no neuron is kept in any layer (every neuron at its mean); the correction trains as in the baseline
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: none
---
## Hypothesis

Tests B: how far the correction gets with no neurons at all. Each MLP becomes a linear map of its input plus a constant.

## Predictions

- B true: validation KL within a factor of 2 of the 5% baseline's (about 0.31 nats); the neurons then add little and which ones are kept can matter little
- B false: KL above 1 nat, so the kept neurons carry most of the baseline's quality
- output_share_from_kept_neurons is 0 in every layer; single_layer_fvu shows which layers a linear map replaces well
