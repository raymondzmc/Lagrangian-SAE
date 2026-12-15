# Postmortem: il8-topk-distil-fresh-b1-lr1e-05-K9216-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-8B, seed 1, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 9216 against K 9216, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.99% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.376 against train_kl_window_mean 0.415 over the last 10% of steps (-9.2%)
- (o) Probe KL 4.4800 before the first update and 0.3704 at the last; training KL -0.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1750: spike: one training batch at 1.24 nats against a mean of 0.468 before it
- (o) step 2000: spike: one training batch at 0.968 nats against a mean of 0.430 before it
- (o) step 3350: spike: one training batch at 0.911 nats against a mean of 0.426 before it
- (o) step 4100: best validation_kl on the probe batch: 0.362 nats
- (o) step 5000: kept set never stops changing (final rate 0.350 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.4176**; top-k + trained correction of this count and seed 0.4915 (-15.0%); the method 0.4500 (-7.2%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (0.4176 against 0.4915 and 0.4500: -15.0% and -7.2%).

## 5. Where the gap comes from

- (o) It trains 8,191,845,760 numbers against the correction's 1,208,107,008 (6.8 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 2122).
- (o) Probe KL 4.48 before the first update, 0.792 at step 100 and 0.3704 at the last.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends -15.0% from top-k + trained correction and -7.2% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256). Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4162; the method 0.4523 (+8.7% against this run); top-k + trained correction 0.4915. M1 at 256 a layer on Qwen3-8B, seed 1; weights trained.
