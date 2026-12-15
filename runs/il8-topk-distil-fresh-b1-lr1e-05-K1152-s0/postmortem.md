# Postmortem: il8-topk-distil-fresh-b1-lr1e-05-K1152-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), Qwen3-8B, seed 0, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1152 against K 1152, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.01% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.756 against train_kl_window_mean 0.843 over the last 10% of steps (-10.2%)
- (o) Probe KL 6.9093 before the first update and 0.7405 at the last; training KL +0.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2300: spike: one training batch at 2.16 nats against a mean of 0.930 before it
- (o) step 2550: spike: one training batch at 2.08 nats against a mean of 0.941 before it
- (o) step 4800: spike: one training batch at 1.79 nats against a mean of 0.839 before it
- (o) step 5000: best validation_kl on the probe batch: 0.740 nats
- (o) step 5000: kept set never stops changing (final rate 0.391 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.8428**; top-k + trained correction of this count and seed 0.8765 (-3.8%); the method 0.7769 (+8.5%).

## 4. Predictions

- Near this model's top-k + trained correction and above the method: **confirmed** (0.8428 against 0.8765 and 0.7769: -3.8% and +8.5%).

## 5. Where the gap comes from

- (o) It trains 8,191,845,760 numbers against the correction's 1,208,107,008 (6.8 times), with no bypass and no offset; 100% of its updates had their gradient clipped (norm above 1; the largest was 949).
- (o) Probe KL 6.91 before the first update, 3.916 at step 100 and 0.7405 at the last.
- (i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.

## 6. Surprises

- (o) Ends -3.8% from top-k + trained correction and +8.5% from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256). Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.8397; the method 0.7745 (-7.8% against this run); top-k + trained correction 0.8757. M1 at 32 a layer on Qwen3-8B, seed 0; weights trained.
