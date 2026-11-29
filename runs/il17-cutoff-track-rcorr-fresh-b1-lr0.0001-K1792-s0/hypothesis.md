---
parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42
change: seed 0 in place of 42 (the data order changes with it)
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The tracked cut-off baseline on Qwen3-1.7B at its rate chosen on validation (seed 42: 0.5205 at 64 a layer at 1e-4, 0.3684 at 128 at 3e-5), for three-seed means against the frozen form. 64 a layer, seed 0.

## Predictions

- between this seed's top-k with the correction and the frozen form
- the scale at scoring within 2% of 1
- under-trained
