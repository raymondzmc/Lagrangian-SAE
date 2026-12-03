---
parent: il06-topk-pub-reconskip-fresh-b1-K1792-s42
change: 160,000 contexts in place of 40,000 (four times the budget, fresh text read once), the published recipe otherwise as its 40,000-context run
baseline: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-topk-pub-reconskip-fresh-b1-K1792-s42
---
## Hypothesis

The published recipe has no learning-rate decay, so it may gain more from longer training than a cosine schedule does, or less (it ends at the full rate, noisier). Our tuned top-k at 64 a layer went from 0.4282 (40,000 contexts) to 0.3491 (160,000) on test, 18% lower.

## Predictions

- validation KL 10% to 20% below its own 40,000-context run
- still at or above our tuned top-k at 160,000 contexts (0.349 on test, its validation number in that run's final.json)
- training KL still falling over the last 10% of steps
