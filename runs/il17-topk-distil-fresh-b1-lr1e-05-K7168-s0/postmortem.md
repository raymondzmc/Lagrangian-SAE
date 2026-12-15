# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K7168-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 0, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.68% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.313 against train_kl_window_mean 0.324 over the last 10% of steps (-3.3%)
- (o) Probe KL 2.0315 before the first update and 0.3216 at the last; training KL +1.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2300: spike: one training batch at 0.800 nats against a mean of 0.340 before it
- (o) step 3000: spike: one training batch at 0.732 nats against a mean of 0.347 before it
- (o) step 4350: spike: one training batch at 0.849 nats against a mean of 0.319 before it
- (o) step 4450: best validation_kl on the probe batch: 0.303 nats
- (o) step 5000: kept set never stops changing (final rate 0.371 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.3252**; top-k + trained correction of this count and seed 0.2924 (+11.2%); the method 0.2607 (+24.8%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (0.3252 against 0.2924 and 0.2607: +11.2% and +24.8%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 383).
- (o) Probe KL 2.03 before the first update, 0.516 at step 100 and 0.3216 at the last. Top-k + trained correction of this count and seed: 0.431 and 0.2839.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +11.2% from top-k + trained correction and +24.8% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3263; the method 0.2613 (-19.9% against this run); top-k + trained correction 0.2934. M1 at 256 a layer on Qwen3-1.7B, seed 0; weights trained.
