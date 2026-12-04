# Postmortem: il06-fixedkl-pilot-a1-t0.3339-K3584-s42

Step 6 follow-up: attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer),
thresholds starting from the 128-a-layer cut-off, Qwen3-0.6B, seed 42. Sections 1 to 6 written before the test number
was read.

## 1. Health (observed)

Eight spike windows, all early. Validation KL changes by +0.62% of itself over the last 10% of steps (rising slightly
as the count falls). The count is still falling at the end (2,918 a token at step 4,000, 2,472 at the last step in
training; the validation count, at the scoring gate, 2,542).

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 1,105 (longer than at the 64 target, 558); the count peaks at 9,917 a token (2.8 times
its start) at step 1,184, then falls (6,213 at 2,000, 3,972 at 3,000).

## 3. Comparison (observed)

Validation KL 0.3312 at 90.8 a layer, against the target 0.3339 (-0.8%) and step 2's 83.2 a layer (+9.2%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**, narrowly on the count (+9.2% against a 10% window).
- the count rises early to about 3 times its start and comes down, still falling at the end: **confirmed** (2.8 times;
  still falling).

## 5. Where the gap comes from (inferred)

The count is still falling at the end and ends 9% above step 2's: the balloon lasts longer at this target (the KL
reaches 0.334 later than 0.428), so less of the run is spent shedding neurons.

## 6. Surprises

None beyond attempt 1's.

## 7. Verdict

Pass (narrow on the count). Test: KL 0.3295 at 90.6 a layer.
