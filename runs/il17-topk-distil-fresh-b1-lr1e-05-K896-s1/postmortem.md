# Postmortem: il17-topk-distil-fresh-b1-lr1e-05-K896-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-1.7B, seed 1, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +9.85% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.760 against train_kl_window_mean 0.791 over the last 10% of steps (-3.9%)
- (o) Probe KL 8.6170 before the first update and 0.9219 at the last; training KL +0.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 4150: spike: one training batch at 1.65 nats against a mean of 0.812 before it
- (o) step 4850: best validation_kl on the probe batch: 0.722 nats
- (o) step 5000: kept set never stops changing (final rate 0.570 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 1.0129**; top-k + trained correction of this count and seed 0.7422 (+36.5%); the method 0.6382 (+58.7%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (1.0129 against 0.7422 and 0.6382: +36.5% and +58.7%).

## 5. Where the gap comes from

- (o) It trains 2,032,176,512 numbers against the correction's 234,938,368 (8.6 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 1843).
- (o) Probe KL 8.62 before the first update, 2.090 at step 100 and 0.9219 at the last. Top-k + trained correction of this count and seed: 1.227 and 0.7036.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends +36.5% from top-k + trained correction and +58.7% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).

## 7. Verdict

- **baseline.** Test KL at exactly K 1.0159; the method 0.6372 (-37.3% against this run); top-k + trained correction 0.7325. M1 at 32 a layer on Qwen3-1.7B, seed 1; weights trained.
