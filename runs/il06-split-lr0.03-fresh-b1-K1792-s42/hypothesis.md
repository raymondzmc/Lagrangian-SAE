---
parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
change: each layer keeps the top of its magnitude ranking, the number it keeps moved by one trained shift a layer (rate 0.03); the joint arm's multiplier holds the total at K; the count is the same at every token (candidate D2)
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

Candidate D2 of Amendment 1: the learned split of K across layers alone. Top-k's ranking, exact counts, 28 trained numbers. Round 1's evidence for the split at 154 a layer (2.3%) was inside the noise; at 30% the split was worth 17.9%. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

## Predictions

- at step 0 it is the baseline (64 a layer, probe KL equal to the baseline's)
- the split it learns moves neurons from layers 1 to 9 to layers 16 to 21 and 26, as every learned split so far
- D2 carries the old joint arm's lead: within 4.3% of 0.3807. Then a count varying by token and the choice of neurons add nothing
- D2 is nearer the baseline than the joint arm: the lead needs the free count or the choice of neurons
- the training count stays within 2% of K (the multiplier holds a count that answers to the shifts)
