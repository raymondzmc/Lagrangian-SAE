---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
change: none: an exact repeat, run so that its trained weights are kept for the behaviour measures (the first run was collected without them)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
mask_alone: none
previous_best: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
---
## Hypothesis

Top-k with the trained correction draws no random numbers once the data order is fixed, so the repeat is the first run on another GPU.

## Predictions

- test KL reproduces the first run's 0.25146233604281554 to every stored digit, as the 33 repeats of 30 Nov did
