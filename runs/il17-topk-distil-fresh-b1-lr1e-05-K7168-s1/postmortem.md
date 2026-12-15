# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K7168-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 1, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.23% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.321 against train_kl_window_mean 0.325 over the last 10% of steps (-1.4%)
- (o) Probe KL 2.0315 before the first update and 0.3213 at the last; training KL -1.3% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 950: spike: one training batch at 0.816 nats against a mean of 0.375 before it
- (o) step 2000: spike: one training batch at 0.780 nats against a mean of 0.339 before it
- (o) step 3300: spike: one training batch at 0.684 nats against a mean of 0.330 before it
- (o) step 3350: best validation_kl on the probe batch: 0.313 nats
- (o) step 5000: kept set never stops changing (final rate 0.365 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.3243**; top-k + trained correction of this count and seed 0.2970 (+9.2%); the method 0.2589 (+25.3%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.3243 against 0.2970 and 0.2589: +9.2% and +25.3%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 78).
- (o) Probe KL 2.03 before the first update, 0.510 at step 100 and 0.3213 at the last. Top-k + trained correction of this count and seed: 0.442 and 0.2994.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +9.2% from top-k + trained correction and +25.3% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3249; the method 0.2593 (-20.2% against this run); top-k + trained correction 0.2976. M1 at 256 a layer on Qwen3-1.7B, seed 1; weights trained.
