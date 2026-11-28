---
parent: il06-split-cont-lr0.01-K1792-s42
change: a trained scale per neuron inside each layer's ranking as well (scales and shifts at rate 0.001), from the same start
baseline: il06-topk-rcorr-cont-K1792-s42
mask_alone: none
previous_best: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

Candidate D1 of Amendment 1 as worded: rank inside each layer by a learned scale times the magnitude, scales from 1, from the trained baseline, the multiplier kept so the split is learned. Round 2's scale inside a fixed-count top-k did harm at rates 0.01 and above and nothing at 0.003.

## Predictions

- at step 0 identical to the continued baseline
- D1 adds to D2: at least 4.3% below il06-split-cont-lr0.01-K1792-s42
- the scales do harm again: above it, with the share inside own-count top-k falling under 0.9
- the lower rate is the safer one
