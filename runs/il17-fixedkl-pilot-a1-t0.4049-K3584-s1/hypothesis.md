---
parent: il17-fixedkl-pilot-a1-t0.4049-K3584-s42
change: seed 1 (data order 1) in place of 42; attempt 1's controller at the 128-a-layer target (0.4049) on Qwen3-1.7B, unchanged
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: il17-fixedkl-pilot-a1-t0.4049-K3584-s42
---
## Hypothesis

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

## Predictions

- pass: validation KL within 2% of 0.4049 (0.3968 to 0.4130) and the count within 10% of step 2's 94.5 a layer
  (85.0 to 104.0)
- the count rises above its start early and comes down, as on seed 42
