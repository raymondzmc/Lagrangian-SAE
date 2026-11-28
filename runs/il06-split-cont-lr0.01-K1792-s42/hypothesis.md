---
parent: il06-topk-rcorr-cont-K1792-s42
change: the split of K across layers is learned (one shift a layer at rate 0.01, the multiplier holding the total) from the same start, on the same schedule and text
baseline: il06-topk-rcorr-cont-K1792-s42
mask_alone: none
previous_best: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

Candidate D2 from the trained baseline: at step 0 it is the baseline exactly.

## Predictions

- at step 0 identical to the continued baseline
- D2 works from a warm start: at least 4.3% below the continued baseline
- within 4.3% of it: the split cannot be learned once the correction has settled around uniform counts
