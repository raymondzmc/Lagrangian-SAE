---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: 32 contexts an update (four batches of 8 accumulated) and 1,250 updates in place of 8 contexts and 5,000: the same 40,000 contexts read, the warm-up over the same 800
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B3: does a larger batch, at the same text read, train the correction better? The gradient is noisier at 8 contexts; with a quarter of the updates the larger batch has to make each one count four times.

## Predictions

- with Adam, four times fewer updates at the same rate move the weights less: at the same rate this run is expected to be worse than 8 contexts an update, and its best rate to be the highest of the three
- compared at matched contexts read along the curve, not only at the end
- if the best of these three is within 3% of the best at 8 contexts, the levels are equal by KL and the cheaper one is kept
