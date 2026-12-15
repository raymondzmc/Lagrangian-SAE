# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K7168-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 42, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +2.02% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.307 against train_kl_window_mean 0.327 over the last 10% of steps (-6.0%)
- (o) Probe KL 2.0315 before the first update and 0.3063 at the last; training KL -1.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1450: spike: one training batch at 0.728 nats against a mean of 0.356 before it
- (o) step 2050: spike: one training batch at 0.753 nats against a mean of 0.349 before it
- (o) step 2950: spike: one training batch at 0.695 nats against a mean of 0.335 before it
- (o) step 4300: best validation_kl on the probe batch: 0.296 nats
- (o) step 5000: kept set never stops changing (final rate 0.358 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.3230**; top-k + trained correction of this count and seed 0.2952 (+9.4%); the method 0.2582 (+25.1%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.3230 against 0.2952 and 0.2582: +9.4% and +25.1%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 918).
- (o) Probe KL 2.03 before the first update, 0.534 at step 100 and 0.3063 at the last. Top-k + trained correction of this count and seed: 0.443 and 0.2733.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +9.4% from top-k + trained correction and +25.1% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3255; the method 0.2593 (-20.3% against this run); top-k + trained correction 0.2958. M1 at 256 a layer on Qwen3-1.7B, seed 42; weights trained.
