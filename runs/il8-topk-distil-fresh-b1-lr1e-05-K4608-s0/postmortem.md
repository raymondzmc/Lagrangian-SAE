# Postmortem: il8-topk-distil-fresh-b1-lr1e-05-K4608-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-8B, seed 0, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 4608 against K 4608, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.19% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.475 against train_kl_window_mean 0.527 over the last 10% of steps (-9.9%)
- (o) Probe KL 5.7724 before the first update and 0.4655 at the last; training KL +0.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 850: spike: one training batch at 2.43 nats against a mean of 0.651 before it
- (o) step 1050: spike: one training batch at 2.48 nats against a mean of 0.651 before it
- (o) step 2400: spike: one training batch at 3.57 nats against a mean of 0.569 before it
- (o) step 4500: best validation_kl on the probe batch: 0.465 nats
- (o) step 5000: kept set never stops changing (final rate 0.339 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.5276**; top-k + trained correction of this count and seed 0.5919 (-10.9%); the method 0.5444 (-3.1%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (0.5276 against 0.5919 and 0.5444: -10.9% and -3.1%).

## 5. Where the gap comes from

- (o) It trains 8,191,845,760 numbers against the correction's 1,208,107,008 (6.8 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 3582).
- (o) Probe KL 5.77 before the first update, 1.265 at step 100 and 0.4655 at the last.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends -10.9% from top-k + trained correction and -3.1% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256). Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5277; the method 0.5423 (+2.8% against this run); top-k + trained correction 0.5915. M1 at 128 a layer on Qwen3-8B, seed 0; weights trained.
