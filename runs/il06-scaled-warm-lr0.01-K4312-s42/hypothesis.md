---
parent: il06-topk-rcorr-warm-K4312-s42
change: a trained scale per neuron inside each layer's top-k (log scale at rate 0.01), from the same start
baseline: il06-topk-rcorr-warm-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

Lead a of the brief: from the trained baseline a selection that contains top-k cannot be worse at step 0; does it get better than the baseline given the same extra steps?

## Predictions

- at step 0 identical to il06-topk-rcorr-warm-K4312-s42 (0.294 on the probe batch)
- F true: at least 5% below il06-topk-rcorr-warm-K4312-s42 at exactly K
- F false: within 2% of it
