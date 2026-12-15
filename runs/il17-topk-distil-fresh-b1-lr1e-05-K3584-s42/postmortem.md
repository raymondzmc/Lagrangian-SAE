# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K3584-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 42, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.75% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 2.92 against train_kl_window_mean 2.76 over the last 10% of steps (+5.6%)
- (o) Probe KL 3.6167 before the first update and 3.0015 at the last; training KL -1.1% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2050: best validation_kl on the probe batch: 0.412 nats
- (o) step 2900: spike: one training batch at 1.86 nats against a mean of 0.588 before it
- (o) step 3000: spike: one training batch at 3.30 nats against a mean of 1.00 before it
- (o) step 5000: kept set never stops changing (final rate 0.232 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 2.7766**; top-k + trained correction of this count and seed 0.4049 (+585.8%); the method 0.3487 (+696.3%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (2.7766 against 0.4049 and 0.3487: +585.8% and +696.3%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 1420).
- (o) Probe KL 3.62 before the first update, 0.784 at step 100 and 3.0015 at the last. Top-k + trained correction of this count and seed: 0.707 and 0.3801.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +585.8% from top-k + trained correction and +696.3% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 2.7801; the method 0.3498 (-87.4% against this run); top-k + trained correction 0.4063. M1 at 128 a layer on Qwen3-1.7B, seed 42; weights trained.
