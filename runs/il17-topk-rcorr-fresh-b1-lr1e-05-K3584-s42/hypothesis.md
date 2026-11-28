---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
change: the correction at 1e-05 in place of 3e-05 (128 neurons a layer, 2.08% of a layer; Qwen3-1.7B, 20,000 fresh contexts)
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The baseline's rate grid on Qwen3-1.7B extended down by one value, as the first seven runs' prediction said it would be if 3e-5 came out best: it did at 128 a layer (0.4049 against 0.4363 at 1e-4), and at 64 the two are 3.7% apart (0.5689 and 0.5480) with a data-order noise of 4.7%. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-5 at 5% and 10% of a layer.

## Predictions

- within 4.7% of 3e-5's 0.4049 or above it; if more than 4.7% below, the grid goes down once more (3e-6)
- no spike windows (3e-5 had none; 1e-4 had 13 to 25)
- still improving at the end, more steeply than 3e-5 (-5.4% over the last 20% of tokens)

The baseline's rate at each count is the one with the lowest validation KL at exactly K, averaged over the data orders run at that rate.
