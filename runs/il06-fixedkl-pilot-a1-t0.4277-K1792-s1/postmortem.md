# Postmortem: il06-fixedkl-pilot-a1-t0.4277-K1792-s1

Step 6 follow-up: attempt 1's controller at the 64-a-layer target (0.4277), Qwen3-0.6B, seed 1 (data order 1),
thresholds starting from 64 a layer. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply: no count target)

- reached the count: no (active_count 1177 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.416 against train_kl_window_mean 0.422 over the last 10% of steps (-1.4%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 563; the count peaks at 4,644 a token at step 1327
(2.6 times its start) and then falls; over the last 1,000 steps: 1,385, 1,306, 1,238, 1,173, 1,215.

## 3. Comparison (observed)

Validation KL 0.4227 at 42.4 a layer, against the target 0.4277 (-1.2%) and step 2's 39.5 a layer
(+7.4%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**.
- the count rises early and comes down, still falling at the end: **confirmed**.

## 5. Where the gap comes from (inferred)

As in the seed-42 runs: the count is still falling when the run ends, so it ends above step 2's interpolation (by 5% to
15% across the six runs), and the running KL wanders around the target by a few percent as the count moves.

## 6. Surprises

None.

## 7. Verdict

Pass. Test: KL 0.4215 at 42.3 a layer.
