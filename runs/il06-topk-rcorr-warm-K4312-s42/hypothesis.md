---
parent: il06-topk-rcorr-K4312-s42
change: starts from the finished baseline (its trained correction) and trains 5,000 more steps on the same schedule
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

The baseline for the warm-start pair: whatever a second 5,000 steps from the finished correction is worth.

## Predictions

- validation_kl at step 0 equals the finished baseline's probe value (0.294)
- the restart at the full rate 1e-4 first makes it worse, then better: probe KL above 0.294 for the first 1,000 steps
- ends below 0.309 at exactly K; about as low as il06-topk-rcorr-10k-K4312-s42 if length is what matters
