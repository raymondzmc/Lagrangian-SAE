---
parent: il17-fixedkl-pilot-a1-t0.5480-K1792-s42
change: seed 1 (data order 1) in place of 42; attempt 1's controller at the 64-a-layer target (0.548) on Qwen3-1.7B, unchanged
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il17-fixedkl-pilot-a1-t0.5480-K1792-s42
---
## Hypothesis

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

## Predictions

- pass: validation KL within 2% of 0.548 (0.5370 to 0.5590) and the count within 10% of step 2's 46.0 a layer
  (41.4 to 50.6)
- the count rises above its start early and comes down, as on seed 42
