# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K896-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 42, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by -0.34% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.707 against train_kl_window_mean 0.784 over the last 10% of steps (-9.9%)
- (o) Probe KL 8.6170 before the first update and 0.7210 at the last; training KL -1.1% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 4950: best validation_kl on the probe batch: 0.695 nats
- (o) step 5000: kept set never stops changing (final rate 0.424 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.7772**; top-k + trained correction of this count and seed 0.7120 (+9.1%); the method 0.6305 (+23.3%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.7772 against 0.7120 and 0.6305: +9.1% and +23.3%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 2999).
- (o) Probe KL 8.62 before the first update, 2.068 at step 100 and 0.7210 at the last. Top-k + trained correction of this count and seed: 1.236 and 0.6434.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +9.1% from top-k + trained correction and +23.3% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.7799; the method 0.6288 (-19.4% against this run); top-k + trained correction 0.7084. M1 at 32 a layer on Qwen3-1.7B, seed 42; weights trained.
