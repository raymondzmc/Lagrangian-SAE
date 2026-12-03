---
parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
change: the frozen form's own one-sided multiplier on the count kept as a ceiling at the starting count (1,792 a token), beside attempt 1's KL-driven price, which is unchanged
baseline: il06-topk-pub-reconskip-fresh-b1-K1792-s42
mask_alone: none
previous_best: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
---
## Hypothesis

Attempt 1's count rose to 5,428 a token in its first 900 steps, while the KL was above the target and the price at
0, and was still coming down at step 2,100 (2,359). With a ceiling at the start, the count can only fall from 64 a
layer, and the KL-driven price lowers it once the KL is under the target.

## Predictions

- the count stays at or under 1,792 (within the ceiling's 1% overshoot) throughout
- the KL-driven price is 0 until the running KL first reaches 0.4277 (expected near step 1,500 at 64 a layer, where
  the frozen form's KL passes 0.43), then rises
- pass (validation KL 0.419 to 0.436 and 35.5 to 43.4 a layer): possible; the most likely miss is a count still
  falling at the end (above 43.4 a layer), as the price starts late
