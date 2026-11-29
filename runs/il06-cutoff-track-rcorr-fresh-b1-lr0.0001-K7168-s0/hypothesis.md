---
parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s42
change: seed 0 in place of 42 (the data order changes with it)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
mask_alone: none
previous_best: none
---
## Hypothesis

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 0. No change to any arm.

## Predictions

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k
