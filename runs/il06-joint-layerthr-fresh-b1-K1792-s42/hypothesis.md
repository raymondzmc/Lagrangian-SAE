---
parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
change: one trained threshold a layer (28 numbers) in place of one a neuron; inside a layer the largest magnitudes are kept
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

The split across layers and a count free to vary by token, with magnitude ranking forced. At 154 a layer it was 9.0% below the baseline with 28 numbers. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

## Predictions

- share inside own-count top-k 1.00 throughout
- if it is within 4.3% of the old joint arm, the per-neuron thresholds add nothing over a split and a free count
- if it is more than 4.3% above the old joint arm (over 0.397), the choice of neurons inside a layer is worth something at 64
