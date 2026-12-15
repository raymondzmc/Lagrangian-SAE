# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s42

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 42, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.81% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.290 against train_kl_window_mean 0.303 over the last 10% of steps (-4.4%)
- (o) Probe KL 1.1740 before the first update and 0.2823 at the last; training KL -0.3% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1300: spike: one training batch at 0.873 nats against a mean of 0.367 before it
- (o) step 1650: output_share_from_bypass at 90% of its final value
- (o) step 2050: spike: one training batch at 0.777 nats against a mean of 0.359 before it
- (o) step 2150: re-mixing matrix at 90% of its final change
- (o) step 2200: bypass matrix at 90% of its final norm
- (o) step 2950: spike: one training batch at 0.687 nats against a mean of 0.334 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.3013**; top-k + trained correction of this count and seed 0.2952 (+2.1%); the method 0.2582 (+16.7%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **outside** (0.3013 against 0.2952, +2.1%).

## 5. Where the gap comes from

- (o) q has mean norm 0.049 over layers and signs (largest 0.065) and p grew to 1.02 times its starting size (mean size 0.0065), while the re-mixing matrix moved 2.20 from the identity and the bypass has norm 2.12 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 256 kept neurons a layer the sum of p is of order 0.12, so the term writes a vector of norm of order 0.006 (the offset vector's norm: 0.024): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +2.1% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3025; the method 0.2593 (-14.3% against this run); top-k + trained correction 0.2958. M2 at 256 a layer on Qwen3-1.7B, seed 42; our reading of the rank-1 form.
