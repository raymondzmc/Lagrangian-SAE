---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
change: Qwen3-1.7B in place of Qwen3-0.6B (128 neurons a layer is 2.08% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 0.0001
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check on the second model (the skill: again whenever the model changes): the baseline's three-value grid. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-4 at 1% and 1e-5 at 5% and 10%.

## Predictions

- 1e-4 is the best of the three, as on Qwen3-0.6B; if 3e-5 is best the grid is extended down by one value
- still improving at the end (under-trained), as every run on Qwen3-0.6B
- validation not above training by more than 2% (fresh text)
