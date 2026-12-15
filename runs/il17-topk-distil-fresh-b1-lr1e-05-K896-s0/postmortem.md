# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K896-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 0, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.90% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.735 against train_kl_window_mean 0.773 over the last 10% of steps (-4.9%)
- (o) Probe KL 8.6170 before the first update and 0.7155 at the last; training KL +0.1% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 230: spike: one training batch at 3.10 nats against a mean of 1.36 before it
- (o) step 5000: best validation_kl on the probe batch: 0.716 nats
- (o) step 5000: kept set never stops changing (final rate 0.422 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.7716**; top-k + trained correction of this count and seed 0.7174 (+7.6%); the method 0.6351 (+21.5%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.7716 against 0.7174 and 0.6351: +7.6% and +21.5%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 1794).
- (o) Probe KL 8.62 before the first update, 1.995 at step 100 and 0.7155 at the last. Top-k + trained correction of this count and seed: 1.285 and 0.6625.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +7.6% from top-k + trained correction and +21.5% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.7689; the method 0.6318 (-17.8% against this run); top-k + trained correction 0.7156. M1 at 32 a layer on Qwen3-1.7B, seed 0; weights trained.
