# Postmortem: il17-fixedkl-pilot-a1-t0.5480-K1792-s0

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.548 (64 a layer), seed 0 (data order 0).
Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply)

- reached the count: no (active_count 1288 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +3.59% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.527 against train_kl_window_mean 0.536 over the last 10% of steps (-1.6%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 373; the count peaks at 4,191 a token at step 620
(2.3 times its start) and falls; over the last 1,000 steps: 1,576, 1,338, 1,406, 1,314, 1,335.

## 3. Comparison (observed)

Validation KL 0.5464 at 46.8 a layer, against the target 0.548 (-0.3%) and step 2's 46.0 a layer
(+1.7%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**.
- the count rises early and comes down: **confirmed**.

## 5. Where the gap comes from (inferred)

No gap.

## 6. Surprises

None.

## 7. Verdict

Pass. Test: KL 0.5450 at 46.7 a layer.
