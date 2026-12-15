# Postmortem: il8-topk-distil-fresh-b1-lr1e-05-K4608-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-8B, seed 1, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 4608 against K 4608, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.13% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.479 against train_kl_window_mean 0.529 over the last 10% of steps (-9.5%)
- (o) Probe KL 5.7724 before the first update and 0.4670 at the last; training KL -1.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2000: spike: one training batch at 1.19 nats against a mean of 0.556 before it
- (o) step 3950: best validation_kl on the probe batch: 0.466 nats
- (o) step 5000: kept set never stops changing (final rate 0.329 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.5279**; top-k + trained correction of this count and seed 0.5959 (-11.4%); the method 0.5397 (-2.2%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **refuted** (0.5279 against 0.5959 and 0.5397: -11.4% and -2.2%).

## 5. Where the gap comes from

- (o) It trains 8,191,845,760 numbers against the correction's 1,208,107,008 (6.8 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 781).
- (o) Probe KL 5.77 before the first update, 1.325 at step 100 and 0.4670 at the last.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends -11.4% from top-k + trained correction and -2.2% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256). Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5283; the method 0.5398 (+2.2% against this run); top-k + trained correction 0.5944. M1 at 128 a layer on Qwen3-8B, seed 1; weights trained.
