# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K3584-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 1, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.58% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 3.25 against train_kl_window_mean 3.12 over the last 10% of steps (+4.0%)
- (o) Probe KL 3.6167 before the first update and 3.2052 at the last; training KL -4.1% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2400: spike: one training batch at 1.01 nats against a mean of 0.473 before it
- (o) step 2650: best validation_kl on the probe batch: 0.401 nats
- (o) step 3900: spike: one training batch at 2.83 nats against a mean of 0.852 before it
- (o) step 4000: spike: one training batch at 2.87 nats against a mean of 1.25 before it
- (o) step 5000: kept set never stops changing (final rate 0.216 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 3.0193**; top-k + trained correction of this count and seed 0.4026 (+650.0%); the method 0.3515 (+758.9%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (3.0193 against 0.4026 and 0.3515: +650.0% and +758.9%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 2228).
- (o) Probe KL 3.62 before the first update, 0.767 at step 100 and 3.2052 at the last. Top-k + trained correction of this count and seed: 0.690 and 0.3859.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +650.0% from top-k + trained correction and +758.9% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 3.0067; the method 0.3526 (-88.3% against this run); top-k + trained correction 0.4047. M1 at 128 a layer on Qwen3-1.7B, seed 1; weights trained.
