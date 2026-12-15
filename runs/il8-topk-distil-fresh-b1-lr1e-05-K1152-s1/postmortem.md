# Postmortem: il8-topk-distil-fresh-b1-lr1e-05-K1152-s1

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-8B, seed 1, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1152 against K 1152, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -4.08% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.760 against train_kl_window_mean 0.845 over the last 10% of steps (-10.0%)
- (o) Probe KL 6.9093 before the first update and 0.7581 at the last; training KL -2.0% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 270: spike: one training batch at 3.48 nats against a mean of 1.71 before it
- (o) step 1000: spike: one training batch at 2.51 nats against a mean of 1.10 before it
- (o) step 4300: best validation_kl on the probe batch: 0.742 nats
- (o) step 5000: kept set never stops changing (final rate 0.378 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.8467**; top-k + trained correction of this count and seed 0.8903 (-4.9%); the method 0.7749 (+9.3%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.8467 against 0.8903 and 0.7749: -4.9% and +9.3%).

## 5. Where the gap comes from

- (o) It trains 8,191,845,760 numbers against the correction's 1,208,107,008 (6.8 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 1949).
- (o) Probe KL 6.91 before the first update, 3.738 at step 100 and 0.7581 at the last.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends -4.9% from top-k + trained correction and +9.3% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256). Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.8429; the method 0.7732 (-8.3% against this run); top-k + trained correction 0.8867. M1 at 32 a layer on Qwen3-8B, seed 1; weights trained.
