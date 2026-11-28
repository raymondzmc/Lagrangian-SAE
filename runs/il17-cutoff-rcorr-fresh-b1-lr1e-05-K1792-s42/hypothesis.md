---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
change: an untrained magnitude cut-off per layer (64 neurons a token on average, the count free to vary by token) in place of the same count at every token; the correction's rate is 1e-05 in place of 3e-05
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Amendment 2's variable-count baseline on Qwen3-1.7B, on the four rates top-k was given (its grid was extended down to 1e-5). 20,000 fresh contexts, two half-batches of 2 contexts an update. No trained selection.

## Predictions

- below top-k at the same rate by 5% to 10% (top-k: 64 a layer 0.5689, 0.5480, 0.6673 and 128 a layer 0.4049, 0.4363, 0.5933 at 3e-5, 1e-4, 3e-4)
- the best rate is the one that is best for top-k at this count (1e-4 or 3e-5 at 64; 3e-5 or 1e-5 at 128)
- spike windows at 1e-4 and 3e-4, none at 3e-5 and 1e-5
- still improving at the end (under-trained)
