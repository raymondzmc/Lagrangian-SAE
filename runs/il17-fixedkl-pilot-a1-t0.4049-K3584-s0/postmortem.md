# Postmortem: il17-fixedkl-pilot-a1-t0.4049-K3584-s0

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.4049 (128 a layer), seed 0 (data order 0).
Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply)

- reached the count: no (active_count 2601 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.70% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.387 against train_kl_window_mean 0.406 over the last 10% of steps (-4.8%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 375; the count peaks at 7,126 a token at step 479
(2.0 times its start) and falls; over the last 1,000 steps: 3,101, 2,733, 2,810, 2,620, 2,659.

## 3. Comparison (observed)

Validation KL 0.4135 at 93.5 a layer, against the target 0.4049 (+2.1%) and step 2's 94.5 a layer
(-1.1%).

## 4. Predictions (hypothesis.md)

- pass: **refuted**: KL +2.1% of the target (window 2%).
- the count rises early and comes down: **confirmed**.

## 5. Where the gap comes from (inferred)

The count lands within 2% of step 2; the miss is the validation KL, a little past the 2% window. The controller holds the running batch KL at the target, and the validation rows differ from the training batches by a few percent on this model (training-validation gaps of 5% to 8% in its digests).

## 6. Surprises

None.

## 7. Verdict

Fail (narrow, on the KL). Test: KL 0.4142 at 93.3 a layer.
