# Postmortem: il17-fixedkl-pilot-a1-t0.4049-K3584-s42

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.4049 (the tuned top-k validation KL at 128 a layer),
thresholds starting from 128 a layer, the frozen form otherwise (correction at 3e-5), seed 42. Sections 1 to 6
written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply: no count target)

- reached the count: no (active_count 2477 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.375 against train_kl_window_mean 0.410 over the last 10% of steps (-8.4%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 306; the count peaks at 6,975 a token at step 517
(1.9 times its start) and falls; over the last 1,000 steps: 2,649, 2,580, 2,567, 2,413, 2,364.

## 3. Comparison (observed)

Validation KL 0.4085 at 89.1 a layer, against the target 0.4049 (+0.9%) and step 2's 94.5 a layer
(-5.8%).

## 4. Predictions (hypothesis.md)

- pass: **confirmed**.
- may still be falling at the end and end above the window (half the tokens of Qwen3-0.6B): **refuted on the second
  part**: the count ends below step 2's count, inside the window.

## 5. Where the gap comes from (inferred)

No gap beyond the window. Unlike Qwen3-0.6B, where every run ended 5% to 15% above step 2's count, the two Qwen3-1.7B
runs end at or below it.

## 6. Surprises

The controller transfers to Qwen3-1.7B without change and lands closer to step 2's count than on Qwen3-0.6B.

## 7. Verdict

Pass. Test: KL 0.4084 at 88.8 a layer. Seeds 0 and 1 on Qwen3-1.7B not run (the
brief's order: the 128 target and seeds 0 and 1, then Qwen3-1.7B).
