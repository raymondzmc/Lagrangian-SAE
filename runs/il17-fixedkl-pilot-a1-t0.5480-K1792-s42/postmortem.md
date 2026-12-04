# Postmortem: il17-fixedkl-pilot-a1-t0.5480-K1792-s42

Step 6 on Qwen3-1.7B: attempt 1's controller unchanged, target 0.548 (the tuned top-k validation KL at 64 a layer),
thresholds starting from 64 a layer, the frozen form otherwise (correction at 3e-5), seed 42. Sections 1 to 6
written before the test number was read.

## 1. Health (observed, digest c; the count line does not apply: no count target)

- reached the count: no (active_count 1245 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.524 against train_kl_window_mean 0.551 over the last 10% of steps (-5.0%)

## 2. Timeline (observed, metrics.jsonl)

The price sits at 0 until step 306; the count peaks at 4,242 a token at step 537
(2.4 times its start) and falls; over the last 1,000 steps: 1,405, 1,335, 1,353, 1,215, 1,203.

## 3. Comparison (observed)

Validation KL 0.5471 at 45.2 a layer, against the target 0.548 (-0.2%) and step 2's 46.0 a layer
(-1.8%).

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

Pass. Test: KL 0.5477 at 45.0 a layer. Seeds 0 and 1 on Qwen3-1.7B not run (the
brief's order: the 128 target and seeds 0 and 1, then Qwen3-1.7B).
