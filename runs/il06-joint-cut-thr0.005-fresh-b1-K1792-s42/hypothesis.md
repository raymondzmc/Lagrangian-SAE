---
parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
change: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.005), so the mask starts as a magnitude cut-off per layer; in the joint arm each neuron is measured in its own mean magnitude
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K1792-s42
---
## Hypothesis

F (round 1): under the correction the best selection is near magnitude ranking. At 154 a layer this form was 13.0% below the baseline where the old joint arm was 4.0%. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

## Predictions

- at step 0: share inside own-count top-k 1.00, and a probe KL near the baseline's start, not the joint arm's
- F holds at 64: validation KL at exactly K at least 4.3% below the old joint arm (under 0.364) and more than 15% below the baseline (under 0.366)
- F adds nothing at 64: within 4.3% of the old joint arm (0.364 to 0.397). At 64 the old arm already leads by 12%, so there may be less left to gain than at 154
- the lower rate is at least as good as the higher (round 2: 0.005 was 3% better than 0.02)
