---
parent: il06-topk-rcorr-K4312-s42
change: 10,000 steps in place of 5,000 (a second pass over the 40,000 training contexts); the cosine schedule stretches with it
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: il06-joint-K4312-s42
---
## Hypothesis

E: the baseline was still improving by 2.5% per 500 steps at step 5,000.

## Predictions

- validation KL at exactly K more than 5% below the 5,000-step baseline's 0.309
- still improving at the end: yes again, by less
- train-validation gap stays negative (no over-fitting from the second pass); if validation is above training, the second pass is memorised
