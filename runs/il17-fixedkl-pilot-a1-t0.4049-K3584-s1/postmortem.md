# Postmortem: il17-fixedkl-pilot-a1-t0.4049-K3584-s1

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.4049 (128 a layer), seed 1 (data order 1).
Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply)

- reached the count: no (active_count 2552 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.381 against train_kl_window_mean 0.401 over the last 10% of steps (-5.1%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 347; the count peaks at 6,799 a token at step 406
(1.9 times its start) and falls; over the last 1,000 steps: 2,803, 2,739, 2,709, 2,638, 2,513.

## 3. Comparison (observed)

Validation KL 0.3990 at 93.1 a layer, against the target 0.4049 (-1.5%) and step 2's 94.5 a layer
(-1.5%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**.
- the count rises early and comes down: **confirmed**.

## 5. Where the gap comes from (inferred)

No gap.

## 6. Surprises

None.

## 7. Verdict

Pass. Test: KL 0.4013 at 92.8 a layer.
