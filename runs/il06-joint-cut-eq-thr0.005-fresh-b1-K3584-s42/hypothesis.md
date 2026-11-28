---
parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
change: the count is held at K from both sides: a multiplier that may turn negative on the signed relative distance from K, in place of one that only bounds the count from above
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
mask_alone: none
previous_best: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
---
## Hypothesis

Round 4: the kept form ends training 1.2% to 2.0% under K at 128 a layer with the multiplier at or near zero, and is brought to K at scoring by a scale it was not trained at. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

## Predictions

- the count ends within 0.5% of K and the scale for exactly K within 0.3% of 1
- the multiplier is negative for part of the run
- validation KL at exactly K 0.5% to 1.5% under the kept form's 0.2898 (1.5% more neurons are worth about 0.6% by the slope of KL against K; the scale's mismatch is the rest)
- if it is above the kept form: a count pushed up by a negative multiplier keeps neurons the loss did not ask for
