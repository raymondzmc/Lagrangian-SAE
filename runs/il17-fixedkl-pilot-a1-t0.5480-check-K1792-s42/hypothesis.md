---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: the 100-step full-size check of attempt 1's controller on Qwen3-1.7B at the 64-a-layer target (0.548, the tuned top-k validation KL there), thresholds starting from 64 a layer, the frozen form otherwise (correction at 3e-5)
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
---
## Hypothesis

The controller that passed on Qwen3-0.6B (attempt 1) needs no change on Qwen3-1.7B: KL and the price per neuron are on
the same scales.

## Predictions

- runs without error and fits the card for 100 steps (a check; no pass reading)
- -
