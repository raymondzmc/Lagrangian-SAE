# Postmortem: il17-fixedkl-pilot-a1-t0.5480-K1792-s1

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.548 (64 a layer), seed 1 (data order 1).
Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply)

- reached the count: no (active_count 1245 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.502 against train_kl_window_mean 0.538 over the last 10% of steps (-6.7%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 250; the count peaks at 4,366 a token at step 406
(2.4 times its start) and falls; over the last 1,000 steps: 1,407, 1,361, 1,322, 1,289, 1,195.

## 3. Comparison (observed)

Validation KL 0.5347 at 45.1 a layer, against the target 0.548 (-2.4%) and step 2's 46.0 a layer
(-1.9%).

## 4. Predictions (hypothesis.md)

- pass: **refuted**: KL -2.4% of the target (window 2%).
- the count rises early and comes down: **confirmed**.

## 5. Where the gap comes from (inferred)

The count lands within 2% of step 2; the miss is the validation KL, a little past the 2% window. The controller holds the running batch KL at the target, and the validation rows differ from the training batches by a few percent on this model (training-validation gaps of 5% to 8% in its digests).

## 6. Surprises

None.

## 7. Verdict

Fail (narrow, on the KL). Test: KL 0.5401 at 44.9 a layer.
