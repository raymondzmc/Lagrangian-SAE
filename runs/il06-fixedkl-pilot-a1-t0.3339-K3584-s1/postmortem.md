# Postmortem: il06-fixedkl-pilot-a1-t0.3339-K3584-s1

Step 6 follow-up: attempt 1's controller at the 128-a-layer target (0.3339), Qwen3-0.6B, seed 1 (data order 1),
thresholds starting from 128 a layer. Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply: no count target)

- reached the count: no (active_count 2661 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.319 against train_kl_window_mean 0.323 over the last 10% of steps (-1.3%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 934; the count peaks at 10,592 a token at step 1354
(3.0 times its start) and then falls; over the last 1,000 steps: 3,004, 2,952, 2,848, 2,715, 2,729.

## 3. Comparison (observed)

Validation KL 0.3257 at 95.6 a layer, against the target 0.3339 (-2.5%) and step 2's 83.2 a layer
(+14.9%).

## 4. Predictions (hypothesis.md)

- pass: **refuted**: KL -2.5% of the target (window 2%); count +14.9% of step 2's (window 10%).
- the count rises early and comes down, still falling at the end: **confirmed**.

## 5. Where the gap comes from (inferred)

As in the seed-42 runs: the count is still falling when the run ends, so it ends above step 2's interpolation (by 5% to
15% across the six runs), and the running KL wanders around the target by a few percent as the count moves.

## 6. Surprises

The miss is on the KL as much as on the count: the controller holds the running KL near the target, but the validation KL at the end differs from it by more than 2% on this seed.

## 7. Verdict

Fail (narrow). Test: KL 0.3243 at 95.4 a layer.
