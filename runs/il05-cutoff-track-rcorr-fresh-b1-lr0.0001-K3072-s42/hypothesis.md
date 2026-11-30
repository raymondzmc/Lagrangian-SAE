---
parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42
change: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 128 neurons a layer is 2.63% of a layer; every arm's correction at 1e-4, not tuned on this model
baseline: il05-topk-rcorr-fresh-b1-lr0.0001-K3072-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

## Predictions

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained
