---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: attempt 1's controller on Qwen3-1.7B at the 128-a-layer target (0.4049, the tuned top-k validation KL there), thresholds starting from 128 a layer, the frozen form otherwise (correction at 3e-5)
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
---
## Hypothesis

The controller that passed on Qwen3-0.6B (attempt 1) needs no change on Qwen3-1.7B: KL and the price per neuron are on
the same scales.

## Predictions

- pass: validation KL within 2% of 0.4049 (0.3968 to 0.4130) and the count within 10% of step 2's 94.5 a layer (85.0 to 104.0)
- the count rises above its start early and comes down, as on Qwen3-0.6B; with 5,000 steps of 4 contexts (half the tokens of Qwen3-0.6B) it may still be falling at the end and end above the window
