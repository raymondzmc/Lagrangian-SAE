# Postmortem: il06-fixedkl-pilot-a1-t0.4277-K1792-s0

Step 6 follow-up: attempt 1's controller at the 64-a-layer target (0.4277), Qwen3-0.6B, seed 0 (data order 0),
thresholds starting from 64 a layer. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply: no count target)

- reached the count: no (active_count 1201 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.417 against train_kl_window_mean 0.427 over the last 10% of steps (-2.2%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 610; the count peaks at 5,207 a token at step 1176
(2.9 times its start) and then falls; over the last 1,000 steps: 1,423, 1,322, 1,364, 1,232, 1,190.

## 3. Comparison (observed)

Validation KL 0.4315 at 43.2 a layer, against the target 0.4277 (+0.9%) and step 2's 39.5 a layer
(+9.3%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**.
- the count rises early and comes down, still falling at the end: **confirmed**.

## 5. Where the gap comes from (inferred)

As in the seed-42 runs: the count is still falling when the run ends, so it ends above step 2's interpolation (by 5% to
15% across the six runs), and the running KL wanders around the target by a few percent as the count moves.

## 6. Surprises

None.

## 7. Verdict

Pass. Test: KL 0.4294 at 43.0 a layer.
