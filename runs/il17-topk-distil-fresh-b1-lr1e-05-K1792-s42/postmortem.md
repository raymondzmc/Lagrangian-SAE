# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K1792-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 42, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1792 against K 1792, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.61% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.548 against train_kl_window_mean 0.590 over the last 10% of steps (-7.1%)
- (o) Probe KL 5.5122 before the first update and 0.5374 at the last; training KL -1.0% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 4950: best validation_kl on the probe batch: 0.533 nats
- (o) step 5000: kept set never stops changing (final rate 0.405 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.5871**; top-k + trained correction of this count and seed 0.5480 (+7.1%); the method 0.4727 (+24.2%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.5871 against 0.5480 and 0.4727: +7.1% and +24.2%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 464).
- (o) Probe KL 5.51 before the first update, 1.164 at step 100 and 0.5374 at the last. Top-k + trained correction of this count and seed: 0.878 and 0.5102.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +7.1% from top-k + trained correction and +24.2% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5876; the method 0.4726 (-19.6% against this run); top-k + trained correction 0.5475. M1 at 64 a layer on Qwen3-1.7B, seed 42; weights trained.
