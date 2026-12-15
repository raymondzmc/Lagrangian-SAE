# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K1792-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 0, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1792 against K 1792, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +28.90% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 1.17 against train_kl_window_mean 1.01 over the last 10% of steps (+16.2%)
- (o) Probe KL 5.5122 before the first update and 1.4688 at the last; training KL +32.7% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 3650: spike: one training batch at 1.34 nats against a mean of 0.631 before it
- (o) step 3900: best validation_kl on the probe batch: 0.543 nats
- (o) step 4350: spike: one training batch at 1.65 nats against a mean of 0.590 before it
- (o) step 4500: spike: one training batch at 1.31 nats against a mean of 0.640 before it
- (o) step 5000: kept set never stops changing (final rate 0.592 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 1.4076**; top-k + trained correction of this count and seed 0.5739 (+145.3%); the method 0.4743 (+196.7%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (1.4076 against 0.5739 and 0.4743: +145.3% and +196.7%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 797).
- (o) Probe KL 5.51 before the first update, 1.210 at step 100 and 1.4688 at the last. Top-k + trained correction of this count and seed: 0.823 and 0.5512.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +145.3% from top-k + trained correction and +196.7% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 1.4210; the method 0.4761 (-66.5% against this run); top-k + trained correction 0.5748. M1 at 64 a layer on Qwen3-1.7B, seed 0; weights trained.
